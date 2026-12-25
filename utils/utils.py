import json
import logging
import os
import tempfile
from pathlib import Path

import aiohttp

from config.config import (
    CAMERAS_UUID_FILE,
    EXTRA_CAMERA_GROUP_IDS,
    PASSWORD,
    RELAYS_FILE,
    TOKEN_FILE,
    USERNAME,
)
from core.http_retry import get_retry_client
from utils.path_utils import get_data_path

_LOGGER = logging.getLogger(__name__)


def _atomic_write_json(path: str, data) -> None:
    """Атомарно записывает JSON и ограничивает права доступа к файлу."""
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass
        raise


def get_json_data(filename: str) -> dict:
    try:
        with open(filename, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Файл {filename} не найден")


def write_json_to_file(data, filename: str) -> None:
    _atomic_write_json(filename, data)


def _select_group(groups: list[dict]) -> str | None:
    """Выбирает группу камер: явная настройка или группа «Свои камеры» (own)."""
    preferred = os.getenv("INTERSVYAZ_CAMERA_GROUP", "").strip()
    if preferred:
        for group in groups:
            if (
                str(group.get("ID", "")) == preferred
                or str(group.get("NAME", "")) == preferred
            ):
                return group.get("ID")
    for group in groups:
        if (
            str(group.get("ID", "")).lower() == "own"
            or str(group.get("NAME", "")) == "Свои камеры"
        ):
            return group.get("ID")
    for group in groups:
        if str(group.get("NAME", "")).startswith("Умный двор"):
            return group.get("ID")
    ignored = {"Улицы Онлайн", "Свои камеры"}
    for group in groups:
        name = str(group.get("NAME", ""))
        group_id = group.get("ID")
        if name and name not in ignored and str(group_id).isdigit():
            return group_id
    return None


def important_files_exists() -> list[str]:
    """Проверяет наличие необходимых файлов, возвращает список отсутствующих (по имени)."""
    required_files = [RELAYS_FILE, TOKEN_FILE, CAMERAS_UUID_FILE]
    needed = []
    for f in required_files:
        if not Path(get_data_path(f)).exists():
            needed.append(f)
    return needed


async def _get_extra_cameras(
    client,
    token: str,
    own_group_id: str,
    existing_uuids: set[str],
) -> list[dict]:
    """Добавляет камеры из доп. групп, только если они явно есть в camera_relay_map."""
    from core.auth import get_group_cameras
    from core.camera import has_camera_relay_mapping

    extras: list[dict] = []
    for extra_group_id in EXTRA_CAMERA_GROUP_IDS:
        if extra_group_id == str(own_group_id):
            continue
        raw = await get_group_cameras(
            client,
            token,
            extra_group_id,
            save_path=get_data_path(f"group_cameras_{extra_group_id}.json"),
        )
        if not raw:
            continue
        for camera in raw:
            camera_uuid = str(camera.get("UUID") or "")
            if not camera_uuid or camera_uuid in existing_uuids:
                continue
            if not has_camera_relay_mapping(camera_uuid):
                continue
            existing_uuids.add(camera_uuid)
            extras.append(camera)
            _LOGGER.info(
                f"[{camera_uuid}] Камера добавлена из группы {extra_group_id} "
                f"по camera_relay_map ({camera.get('NAME', '')})"
            )
    return extras


async def _build_important_cameras_file(client, token: str) -> list[str]:
    """Берёт сырой JSON камер own + доп. групп, выбирает рабочие по snapshot и сверяет с реле."""
    from core.auth import get_group_cameras, get_group_id
    from core.camera import choose_working_cameras, match_cameras_with_relays

    group_id = await get_group_id(client, token)
    if not group_id:
        _LOGGER.error("Не удалось определить группу камер")
        return []
    own_cameras = await get_group_cameras(client, token, group_id)
    if not own_cameras:
        _LOGGER.error(f"Не удалось получить камеры группы {group_id}")
        return []
    candidates = list(own_cameras)
    existing_uuids = {
        str(camera.get("UUID")) for camera in candidates if camera.get("UUID")
    }
    candidates.extend(await _get_extra_cameras(client, token, group_id, existing_uuids))

    working = await choose_working_cameras(client, token, candidates)
    if not working:
        _LOGGER.warning("Не осталось рабочих камер")
        return []
    uuids = match_cameras_with_relays(working)
    if not uuids:
        _LOGGER.warning("Ни одна камера не сопоставилась с реле")
        return []
    with open(get_data_path(CAMERAS_UUID_FILE), "w", encoding="utf-8") as f:  # noqa: ASYNC230
        f.writelines(uid + "\n" for uid in uuids)
    _LOGGER.info(
        f"Создан {CAMERAS_UUID_FILE} с {len(uuids)} UUID "
        f"(own: {len(own_cameras)}, доп.: {len(candidates) - len(own_cameras)})"
    )
    return uuids


async def refresh_cameras_list_from_group() -> list[str]:
    """Обновляет сырой JSON камер и important_cameras.txt по группе own."""
    token_info = get_json_data(get_data_path(TOKEN_FILE))
    token = token_info.get("token")
    if not token:
        _LOGGER.error("Токен не найден, невозможно обновить список камер")
        return []
    try:
        async with aiohttp.ClientSession() as sess:
            client = get_retry_client(sess)
            return await _build_important_cameras_file(client, token)
    except Exception:
        _LOGGER.exception("Не удалось обновить список камер из группы")
        return []


async def take_needed_files(needed_files: list[str]) -> None:
    """Скачивает недостающие файлы через API и создаёт их в папке data."""
    from core.auth import get_relay_data, get_token

    async with aiohttp.ClientSession() as sess:
        client = get_retry_client(sess)
        if TOKEN_FILE in needed_files:
            token_data = await get_token(
                client=client,
                username=USERNAME,
                password=PASSWORD,
            )
            write_json_to_file(token_data, get_data_path(TOKEN_FILE))

        token_info = get_json_data(get_data_path(TOKEN_FILE))
        token = token_info["token"]

        if RELAYS_FILE in needed_files:
            await get_relay_data(
                client=client,
                token=token,
                save_path=get_data_path(RELAYS_FILE),
            )

        if CAMERAS_UUID_FILE in needed_files:
            await _build_important_cameras_file(client, token)

            path = os.path.join("data", "relays.json")
            if os.path.exists(path):
                size = os.path.getsize(path)
                _LOGGER.info(
                    f"Размер файла relays.json после take_needed_files: {size} байт"
                )
                if size == 0:
                    _LOGGER.error("Файл пуст сразу после take_needed_files!")
            else:
                _LOGGER.error(f"Файл {path} не существует после take_needed_files!")

import asyncio
import json
import logging
import os
import re

import aiohttp
import cv2
import numpy as np

from config.config import (
    BASE_URL_CAM,
    CAMERA_RELAY_MAP_FILE,
    CAMERAS_UUID_FILE,
    GROUP_CAMERAS_FILE,
    MSE_STREAM_QUALITY,
    RELAYS_FILE,
    TOKEN_FILE,
    USE_REALTIME_HLS,
)
from core.auth import get_relay_data
from core.exceptions import APIError
from core.http_retry import get_retry_client
from utils.path_utils import get_data_path
from utils.utils import get_json_data

_LOGGER = logging.getLogger(__name__)

_relays_cache = {}
_camera_relay_map = {}
_cache_last_update = 0
_cache_lock = asyncio.Lock()


def load_camera_relay_map(filepath: str | None = None) -> dict:
    """Загружает соответствие UUID камеры -> UUID реле (ENTRANCE_UID)."""
    global _camera_relay_map
    if filepath is None:
        filepath = get_data_path(CAMERA_RELAY_MAP_FILE)
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        _camera_relay_map = {}
        return _camera_relay_map
    except json.JSONDecodeError as e:
        _LOGGER.error(f"Ошибка формата JSON в {filepath}: {e}")
        _camera_relay_map = {}
        return _camera_relay_map
    if not isinstance(data, dict):
        _LOGGER.error(f"Ожидался объект в {filepath}, получено {type(data).__name__}")
        _camera_relay_map = {}
        return _camera_relay_map
    _camera_relay_map = {
        str(camera_uuid): str(relay_uuid)
        for camera_uuid, relay_uuid in data.items()
        if isinstance(camera_uuid, str) and isinstance(relay_uuid, str)
    }
    _LOGGER.info(f"[Кеш] Загружено соответствий камера->реле: {len(_camera_relay_map)}")
    return _camera_relay_map


def get_camera_uuid_list() -> list[str]:
    """Читает список UUID из файла внутри data/."""
    try:
        with open(get_data_path(CAMERAS_UUID_FILE), "r") as f:
            return [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        return []


def get_camera_stream_url_from_uuid(uuid: str) -> str:
    token_info = get_json_data(get_data_path(TOKEN_FILE))
    token = token_info.get("token")
    if not token:
        raise RuntimeError("Токен не найден. Проверь файл с токеном.")
    realtime = "&realtime=1" if USE_REALTIME_HLS else ""
    return (
        "https://cdn.cams.is74.ru/hls/playlists/multivariant.m3u8"
        f"?uuid={uuid}{realtime}&token=bearer-{token}"
    )


def get_camera_mse_url_from_uuid(
    uuid: str,
    quality: str | None = None,
) -> str:
    token_info = get_json_data(get_data_path(TOKEN_FILE))
    token = token_info.get("token")
    if not token:
        raise RuntimeError("Токен не найден. Проверь файл с токеном.")
    if quality is None:
        quality = MSE_STREAM_QUALITY
    query = f"uuid={uuid}&token=bearer-{token}"
    if quality:
        query += f"&quality={quality}"
    return f"wss://cdn.cams.is74.ru/ws/mse?{query}"


def get_full_info_from_uuid(uuid: str):
    """Читает из файла (без кеша) – используется редко."""
    try:
        with open(get_data_path(RELAYS_FILE), "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Файл {RELAYS_FILE} не найден")
    except json.JSONDecodeError:
        raise ValueError(f"Ошибка формата JSON в {RELAYS_FILE}")
    for item in data:
        if item.get("ENTRANCE_UID") == uuid:
            return item
    raise ValueError(f"Информация о камере с UUID {uuid} не найдена")


def load_group_cameras(filepath: str | None = None) -> list[dict]:
    """Читает сырой JSON камер группы (как пришёл из API)."""
    if filepath is None:
        filepath = get_data_path(GROUP_CAMERAS_FILE)
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        _LOGGER.error(f"Файл {filepath} не найден")
        return []
    except json.JSONDecodeError:
        _LOGGER.error(f"Ошибка формата JSON в {filepath}")
        return []
    if not isinstance(data, list):
        _LOGGER.error(f"Ожидался список камер в {filepath}")
        return []
    return [item for item in data if isinstance(item, dict)]


def has_camera_relay_mapping(camera_uuid: str) -> bool:
    """Есть ли для камеры явное соответствие реле в camera_relay_map.json."""
    return bool(camera_uuid) and camera_uuid in _camera_relay_map


_GATE_RE = re.compile(r"Калитка\s*(\d+)", re.IGNORECASE)


def camera_gate_key(camera: dict) -> str:
    """Ключ калитки для поиска дублей, иначе UUID."""
    name = str(camera.get("NAME") or "")
    match = _GATE_RE.search(name)
    if match:
        return f"Калитка {int(match.group(1))}"
    return str(camera.get("UUID") or name)


def snapshot_is_placeholder(image: np.ndarray) -> bool:
    """True, если снимок — синяя заглушка «плановые работы»."""
    b, g, r = cv2.split(image.astype(np.int16))
    blue_fraction = float(((b - r > 30) & (b - g > 10) & (b > 80)).mean())
    return blue_fraction > 0.5


def snapshot_bytes_look_working(data: bytes) -> bool:
    if not data:
        return False
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return False
    return not snapshot_is_placeholder(image)


async def check_camera_snapshot(client, token: str, camera: dict) -> bool | None:
    """Проверяет snapshot камеры: True — рабочая, False — заглушка, None — не проверить."""
    camera_uuid = str(camera.get("UUID") or "?")
    snapshot = camera.get("SNAPSHOT") or {}
    path = snapshot.get("HD") or snapshot.get("LOSSY")
    if not path:
        _LOGGER.warning(f"[{camera_uuid}] Нет пути snapshot — проверить нельзя")
        return None
    url = f"{BASE_URL_CAM}{path}"
    headers = {"Authorization": f"Bearer {token}"}
    try:
        async with client.get(
            url,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=15),
        ) as resp:
            if resp.status != 200:
                _LOGGER.warning(f"[{camera_uuid}] Snapshot вернул HTTP {resp.status}")
                return None
            data = await resp.read()
    except (aiohttp.ClientError, TimeoutError) as e:
        _LOGGER.warning(f"[{camera_uuid}] Ошибка получения snapshot: {e}")
        return None
    working = await asyncio.to_thread(snapshot_bytes_look_working, data)
    if not working:
        _LOGGER.info(f"[{camera_uuid}] Snapshot — заглушка, камера не работает")
    return working


async def choose_working_cameras(
    client,
    token: str,
    cameras: list[dict],
) -> list[dict]:
    """Убирает дубли (например, «Калитка 3»), оставляя рабочую камеру по snapshot."""
    if not cameras:
        return []
    statuses = await asyncio.gather(
        *(check_camera_snapshot(client, token, camera) for camera in cameras)
    )
    grouped: dict[str, list[tuple[dict, bool | None]]] = {}
    for camera, status in zip(cameras, statuses):
        grouped.setdefault(camera_gate_key(camera), []).append((camera, status))

    selected_uuids: set[str] = set()
    for key, items in grouped.items():
        working = [camera for camera, status in items if status is True]
        unknown = [camera for camera, status in items if status is None]
        if working:
            chosen = working[0]
            if len(working) > 1:
                _LOGGER.warning(
                    f"[{key}] Несколько рабочих камер "
                    f"({', '.join(str(c.get('UUID')) for c in working)}), "
                    f"выбрана {chosen.get('UUID')}"
                )
            elif len(items) > 1:
                _LOGGER.info(
                    f"[{key}] Дубликат: выбрана рабочая камера {chosen.get('UUID')}"
                )
            selected_uuids.add(str(chosen.get("UUID")))
        elif unknown:
            chosen = unknown[0]
            _LOGGER.warning(
                f"[{key}] Не удалось проверить snapshot, оставляю {chosen.get('UUID')}"
            )
            selected_uuids.add(str(chosen.get("UUID")))
        else:
            _LOGGER.warning(
                f"[{key}] Все камеры нерабочие (заглушка), пропущены: "
                + ", ".join(str(c.get("UUID")) for c, _ in items)
            )
    return [c for c in cameras if str(c.get("UUID")) in selected_uuids]


def match_cameras_with_relays(
    cameras: list[dict],
    relays_filepath: str | None = None,
) -> list[str]:
    """Сопоставляет UUID камер с реле из relays.json (напрямую или через map)."""
    if not cameras:
        return []
    relays = load_relays_from_file(relays_filepath)
    if not relays:
        _LOGGER.error("Нет данных реле для сопоставления с камерами")
        return []

    uuids: list[str] = []
    for camera in cameras:
        camera_uuid = camera.get("UUID")
        if not camera_uuid:
            continue
        relay = relays.get(camera_uuid)
        via = "напрямую"
        if relay is None:
            relay_uuid = _camera_relay_map.get(camera_uuid)
            if relay_uuid:
                relay = relays.get(relay_uuid)
                via = f"через map {relay_uuid}"
        camera_name = camera.get("NAME", "")
        if relay is None:
            _LOGGER.warning(
                f"[{camera_uuid}] Нет реле в relays.json — камера пропущена"
                + (f" ({camera_name})" if camera_name else "")
            )
            continue
        if relay.get("HAS_VIDEO") != "1" or relay.get("STATUS_TEXT") != "OK":
            _LOGGER.warning(
                f"[{camera_uuid}] Реле {relay.get('RELAY_ID')} недоступно "
                f"(video={relay.get('HAS_VIDEO')}, "
                f"status={relay.get('STATUS_TEXT')}) — пропущено"
            )
            continue
        _LOGGER.info(
            f"[{camera_uuid}] Камера сопоставлена с реле "
            f"{relay.get('RELAY_ID')} ({via})"
        )
        uuids.append(camera_uuid)
    _LOGGER.info(f"Сопоставлено камер с реле: {len(uuids)} из {len(cameras)}")
    return uuids


def create_camera_uuid_list(
    cameras_filepath: str | None = None,
    relays_filepath: str | None = None,
) -> list[str]:
    """Читает сырой JSON камер группы и сопоставляет их UUID с реле."""
    cameras = load_group_cameras(cameras_filepath)
    return match_cameras_with_relays(cameras, relays_filepath)


def _read_relays_file(filepath: str) -> dict:
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    cache = {}
    for item in data:
        uid = item.get("ENTRANCE_UID")
        if uid:
            cache[uid] = item
    return cache


def load_relays_from_file(filepath: str | None = None) -> dict:
    if filepath is None:
        filepath = get_data_path(RELAYS_FILE)
    try:
        return _read_relays_file(filepath)
    except FileNotFoundError:
        _LOGGER.error(f"Файл {filepath} не найден")
        return {}
    except json.JSONDecodeError:
        _LOGGER.error(f"Ошибка формата JSON в {filepath}")
        return {}


async def _reload_cache_from_file(filepath: str) -> None:
    global _relays_cache, _cache_last_update
    new_cache = _read_relays_file(filepath)
    async with _cache_lock:
        _relays_cache = new_cache
        _cache_last_update = asyncio.get_event_loop().time()
    _LOGGER.info(f"[Кеш] Обновлены данные реле, записей: {len(new_cache)}")


async def refresh_relays_cache():
    filepath = get_data_path(RELAYS_FILE)
    if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
        _LOGGER.warning(f"Файл {filepath} не существует или пуст, получаем из API")
        await fetch_and_update_relays_from_api()
        return
    try:
        await _reload_cache_from_file(filepath)
    except (json.JSONDecodeError, OSError) as e:
        _LOGGER.error(f"Не удалось прочитать {filepath}: {e}, получаем из API")
        await fetch_and_update_relays_from_api()


async def fetch_and_update_relays_from_api():
    """Запрашивает свежие данные реле через API и сохраняет в relays.json внутри data/."""
    token_info = get_json_data(get_data_path(TOKEN_FILE))
    token = token_info.get("token")
    if not token:
        _LOGGER.error("[API] Токен не найден, невозможно обновить relays.json")
        return False
    filepath = get_data_path(RELAYS_FILE)
    try:
        async with aiohttp.ClientSession() as session:
            client = get_retry_client(session)
            await get_relay_data(client, token, save_path=filepath)
        await _reload_cache_from_file(filepath)
        return True
    except APIError as e:
        _LOGGER.error(f"[API] Ошибка при обновлении relays.json: {e}")
        return False
    except (OSError, json.JSONDecodeError) as e:
        _LOGGER.error(f"[Кеш] Не удалось применить обновлённые данные: {e}")
        return False


async def update_relays_periodically(interval_seconds=1800):
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            await fetch_and_update_relays_from_api()
        except asyncio.CancelledError:
            raise
        except Exception:
            _LOGGER.exception("Не удалось периодически обновить данные реле")


def get_relay_info(uuid: str):
    info = _relays_cache.get(uuid)
    if info is not None:
        return info
    relay_uuid = _camera_relay_map.get(uuid)
    if relay_uuid:
        return _relays_cache.get(relay_uuid)
    return None


try:
    _relays_cache = load_relays_from_file()
except FileNotFoundError:
    _LOGGER.warning("Предупреждение: relays.json не найден при старте, кеш пуст")
    _relays_cache = {}
load_camera_relay_map()

import asyncio
import json
import logging
import os
import tempfile

import aiohttp
from aiohttp_retry import RetryClient

from config.config import (
    BASE_URL,
    BASE_URL_CAM,
    GROUP_CAMERAS_FILE,
    PASSWORD,
    RAW_GROUPS_FILE,
    TOKEN_FILE,
    USERNAME,
)
from core.exceptions import APIError
from utils.path_utils import get_data_path

_LOGGER = logging.getLogger(__name__)
_token_refresh_lock = asyncio.Lock()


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


async def get_token(
    client: RetryClient,
    username: str,
    password: str,
) -> dict:
    url = f"{BASE_URL}/auth/mobile"
    payload = {"username": username, "password": password}
    headers = {"Content-Type": "application/json"}

    try:
        async with client.post(url, json=payload, headers=headers) as resp:
            response_text = await resp.text()
            if resp.status == 200:
                data = await resp.json()
                token = data.get("token") or data.get("TOKEN")
                if token:
                    data["token"] = token
                    return data
                _LOGGER.error("Токен отсутствует в ответе")
                _LOGGER.debug(f"[API] {url}\n{response_text}")
            else:
                _LOGGER.error(f"Ошибка авторизации. Статус: {resp.status}")
    except aiohttp.ClientError as e:
        _LOGGER.error(f"Ошибка сети: {e}")
    except APIError as e:
        _LOGGER.error(f"Неучтенная ошибка: {e}")
    raise APIError()


async def get_relay_data(
    client: RetryClient,
    token: str,
    save_path: str,
) -> list[dict]:
    url = f"{BASE_URL}/domofon/relays"
    headers = {"Authorization": f"Bearer {token}"}
    async with client.get(url, headers=headers) as resp:
        if resp.status != 200:
            text = await resp.text()
            _LOGGER.error(f"Ошибка получения реле: {resp.status}, {text[:300]}")
            raise APIError(f"Не удалось получить список реле: HTTP {resp.status}")
        data = await resp.json()
        if isinstance(data, list):
            _atomic_write_json(save_path, data)
            _LOGGER.info("Успешное получение relay_data")
            return data
        _LOGGER.error("API не вернул список реле!")
        raise RuntimeError(f"Проверь апишку {url}")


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
        if str(group.get("ID", "")).lower() == "own" or str(
            group.get("NAME", "")
        ) == "Свои камеры":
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


async def get_group_id(
    client: RetryClient,
    token: str,
) -> str | None:
    url = f"{BASE_URL_CAM}/api/get-group/?selfCams=true"
    headers = {"Authorization": f"Bearer {token}"}
    async with client.get(url, headers=headers) as resp:
        if resp.status != 200:
            _LOGGER.error(f"Ошибка получения групп камер: HTTP {resp.status}")
            return None
        data = await resp.json()
        if isinstance(data, list):
            write_json_to_file(data, get_data_path(RAW_GROUPS_FILE))
            group_id = _select_group(data)
            if group_id is not None:
                return group_id
    return None


async def get_group_cameras(
    client: RetryClient,
    token: str,
    group_id: str,
    save_path: str | None = None,
) -> list[dict]:
    """Возвращает сырой JSON камер группы, сохраняя его в data."""
    url = f"{BASE_URL_CAM}/api/get-group/{group_id}"
    headers = {"Authorization": f"Bearer {token}"}
    async with client.get(url, headers=headers) as resp:
        if resp.status != 200:
            _LOGGER.error(
                f"Ошибка получения камер группы {group_id}: HTTP {resp.status}"
            )
            return []
        data = await resp.json()
        if isinstance(data, list):
            if save_path is None:
                save_path = get_data_path(GROUP_CAMERAS_FILE)
            write_json_to_file(data, save_path)
            return data
        _LOGGER.error(f"API вернул не список камер для группы {group_id}")
        return []


async def get_crm_jwt(
    client: RetryClient,
    access_token: str,
    profile_id: str,
    user_id: str,
    device_id: str,
) -> str:
    url = "https://td-crm.is74.ru/api/auth-lk"
    headers = {
        "Authorization": "Bearer",
        "Platform": "Android",
        "User-Agent": "Mozilla/5.0 (Linux; Android 9; Pixel 10) AppleWebKit/537.36",
        "X-Api-Profile-Id": profile_id,
        "X-Api-Source": "com.intersvyaz.lk",
        "X-Api-User-Id": user_id,
        "X-App-version": "1.30.1",
        "X-Device-Id": device_id,
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
    }
    data = f"token={access_token}&buyerId=1"
    async with client.post(url, headers=headers, data=data) as resp:
        if resp.status != 200:
            text = await resp.text()
            raise APIError(f"auth-lk failed: {text}")
        result = await resp.json()
        return result["TOKEN"]


async def open_door_crm(
    client: RetryClient,
    crm_jwt: str,
    open_url: str,
    totp=None,
) -> bool:
    headers = {
        "Authorization": f"Bearer {crm_jwt}",
        "Content-Type": "application/json",
    }
    payload = {"totp": totp} if totp else {}
    async with client.post(open_url, headers=headers, json=payload) as resp:
        text = await resp.text()
        if resp.status not in (200, 201, 204):
            raise APIError(f"CRM не открыл дверь: HTTP {resp.status}: {text[:300]}")
        _LOGGER.info(f"CRM открыл дверь: HTTP {resp.status}")
        return True


async def open_door_mobile(
    client: RetryClient,
    access_token: str,
    relay_id: str,
) -> bool:
    url = f"https://api.is74.ru/domofon/relays/{relay_id}/open"
    params = {"from": "app"}
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
    }

    max_attempts = 2
    for attempt in range(max_attempts):
        async with client.post(url, params=params, headers=headers, json={}) as resp:
            if resp.status in (200, 201, 204):
                _LOGGER.info(f"[{relay_id}] Дверь успешно открыта")
                return True

            if resp.status == 401:
                if attempt == 0:
                    _LOGGER.warning(f"[{relay_id}] Токен истёк, пробуем обновить")
                    try:
                        async with _token_refresh_lock:
                            file_token = None
                            try:
                                file_info = get_json_data(get_data_path(TOKEN_FILE))
                                file_token = file_info.get("token")
                            except FileNotFoundError:
                                pass
                            if file_token and file_token != access_token:
                                new_token = file_token
                            else:
                                new_token_data = await get_token(
                                    client, USERNAME, PASSWORD
                                )
                                new_token = new_token_data.get("token")
                                if new_token:
                                    write_json_to_file(
                                        new_token_data,
                                        get_data_path(TOKEN_FILE),
                                    )
                        if new_token:
                            headers["Authorization"] = f"Bearer {new_token}"
                            continue
                        _LOGGER.error(f"[{relay_id}] Не удалось получить новый токен")
                        return False
                    except APIError:
                        _LOGGER.exception(f"[{relay_id}] Ошибка при обновлении токена!")
                        return False
                else:
                    _LOGGER.error(
                        f"[{relay_id}] Не удалось открыть дверь даже после обновления токена"
                    )
                    return False
            else:
                text = await resp.text()
                _LOGGER.error(f"[{relay_id}] Ошибка API: {resp.status}, {text}")
    _LOGGER.error(f"[{relay_id}] Превышено количество попыток")
    return False


def get_json_data(filename: str) -> dict:
    try:
        with open(filename, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Файл {filename} не найден")


def write_json_to_file(token_data: dict, filename: str) -> None:
    _atomic_write_json(filename, token_data)

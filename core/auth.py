import json
import logging

import aiohttp

from config.config import BASE_URL, BASE_URL_CAM, PASSWORD, TOKEN_FILE, USERNAME
from core.exceptions import APIError
from core.http_retry import get_retry_client
from utils.path_utils import get_data_path

_LOGGER = logging.getLogger(__name__)


async def get_token(
    session: aiohttp.ClientSession,
    username: str,
    password: str,
) -> dict:
    url = f"{BASE_URL}/auth/mobile"
    payload = {"username": username, "password": password}
    headers = {"Content-Type": "application/json"}

    try:
        async with (
            get_retry_client(session) as client,
            client.post(url, json=payload, headers=headers) as resp,
        ):
            response_text = await resp.text()
            if resp.status == 200:
                data = await resp.json()
                if "TOKEN" in data:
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
    session: aiohttp.ClientSession,
    token: str,
    save_path: str,
) -> list[dict]:
    url = f"{BASE_URL}/domofon/relays"
    headers = {"Authorization": f"Bearer {token}"}
    async with (
        get_retry_client(session) as client,
        client.get(url, headers=headers) as resp,
    ):
        data = await resp.json()
        if isinstance(data, list):
            with open(save_path, "w", encoding="utf-8") as f:  # noqa: ASYNC230
                json.dump(data, f, indent=4, ensure_ascii=False)
            _LOGGER.info("Успешное получение relay_data")
            return data
        _LOGGER.error("API не вернул список реле!")
        raise RuntimeError(f"Проверь апишку {url}")


async def get_group_id(
    session: aiohttp.ClientSession,
    token: str,
) -> str | None:
    url = f"{BASE_URL_CAM}/api/get-group/"
    headers = {"Authorization": f"Bearer {token}"}
    async with (
        get_retry_client(session) as client,
        client.get(url, headers=headers) as resp,
    ):
        data = await resp.json()
        _LOGGER.info(f"Ответ API на group (основной URL): {data}")
        for group in data:
            if group.get("NAME", "").startswith("Умный двор"):
                return group.get("ID")
        # Если не нашли, пробуем с параметром
    url_self = f"{BASE_URL_CAM}/api/get-group/?selfCams=true"
    async with (
        get_retry_client(session) as client,
        client.get(url_self, headers=headers) as resp,
    ):
        data = await resp.json()
        for group in data:
            if group.get("NAME", "") == "Свои камеры":
                return group.get("ID")
    return None


async def get_uuid_cam(
    session: aiohttp.ClientSession,
    token: str,
    group_id: str,
) -> list[str]:
    url = f"{BASE_URL_CAM}/api/get-group/{group_id}"
    headers = {"Authorization": f"Bearer {token}"}
    async with (
        get_retry_client(session) as client,
        client.get(url, headers=headers) as resp,
    ):
        data = await resp.json()
        if isinstance(data, list) and data:
            return [cam["UUID"] for cam in data if "UUID" in cam]
        return []


async def get_crm_jwt(
    session: aiohttp.ClientSession,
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
    async with (
        get_retry_client(session) as client,
        client.post(url, headers=headers, data=data) as resp,
    ):
        if resp.status != 200:
            text = await resp.text()
            raise APIError(f"auth-lk failed: {text}")
        result = await resp.json()
        return result["TOKEN"]


async def open_door_crm(
    session: aiohttp.ClientSession,
    crm_jwt: str,
    open_url: str,
    totp=None,
) -> None:
    headers = {
        "Authorization": f"Bearer {crm_jwt}",
        "Content-Type": "application/json",
    }
    payload = {"totp": totp} if totp else {}
    async with (
        get_retry_client(session) as client,
        client.post(open_url, headers=headers, json=payload) as resp,
    ):
        text = await resp.text()
        _LOGGER.info(f"Status: {resp.status}, Body: {text}")


async def open_door_mobile(
    session: aiohttp.ClientSession,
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
        async with (
            get_retry_client(session) as client,
            client.post(url, params=params, headers=headers, json={}) as resp,
        ):
            if resp.status in (200, 201, 204):
                _LOGGER.info(f"[{relay_id}] Дверь успешно открыта")
                return True

            if resp.status == 401:
                if attempt == 0:
                    _LOGGER.warning(f"[{relay_id}] Токен истёк, пробуем обновить")
                    try:
                        new_token_data = await get_token(session, USERNAME, PASSWORD)
                        new_token = new_token_data.get("TOKEN")
                        if new_token:
                            write_token_to_file(
                                new_token_data,
                                get_data_path(TOKEN_FILE),
                            )
                            headers["Authorization"] = f"Bearer {new_token}"
                            continue
                        else:
                            _LOGGER.error(
                                f"[{relay_id}] Не удалось получить новый токен"
                            )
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


def get_token_from_file(filename: str) -> dict:
    try:
        with open(filename, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Файл {filename} не найден")


def write_token_to_file(token_data: dict, filename: str) -> None:
    with open(filename, "w") as f:
        json.dump(token_data, f, indent=4, ensure_ascii=False)

import asyncio
import json
import logging
import os

import aiohttp

from config.config import (
    CAMERAS_UUID_FILE,
    RELAYS_FILE,
    TOKEN_FILE,
)
from core.auth import get_relay_data, get_token_from_file
from core.exceptions import APIError
from utils.path_utils import get_data_path

_LOGGER = logging.getLogger(__name__)

_relays_cache = {}
_cache_last_update = 0
_cache_lock = asyncio.Lock()


def get_camera_uuid_list() -> list[str]:
    """Читает список UUID из файла внутри data/."""
    try:
        with open(get_data_path(CAMERAS_UUID_FILE), "r") as f:
            return [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        return []


def get_camera_stream_url_from_uuid(uuid: str) -> str:
    token_info = get_token_from_file(get_data_path(TOKEN_FILE))
    token = token_info.get("token")
    if not token:
        raise RuntimeError("Токен не найден. Проверь файл с токеном.")
    return f"https://cdn.cams.is74.ru/hls/playlists/multivariant.m3u8?uuid={uuid}&token=bearer-{token}"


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


def create_camera_uuid_list(filepath: str | None = None) -> list[str]:
    """Создаёт список UUID из relays.json для камер с HAS_VIDEO == '1' и STATUS_TEXT == 'OK'."""
    if filepath is None:
        filepath = get_data_path(RELAYS_FILE)
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        _LOGGER.error(f"Файл {filepath} не найден, невозможно создать список UUID")
        return []
    uuids = []
    for item in data:
        if item.get("HAS_VIDEO") == "1" and item.get("STATUS_TEXT") == "OK":
            uid = item.get("ENTRANCE_UID")
            if uid:
                uuids.append(uid)
    return uuids


def load_relays_from_file(filepath: str | None = None) -> dict:
    if filepath is None:
        filepath = get_data_path(RELAYS_FILE)
    cache = {}
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        _LOGGER.error(f"Файл {filepath} не найден")
        return cache
    except json.JSONDecodeError:
        _LOGGER.error(f"Ошибка формата JSON в {filepath}")
        return cache
    for item in data:
        uid = item.get("ENTRANCE_UID")
        if uid:
            cache[uid] = item
    return cache


async def refresh_relays_cache():
    global _relays_cache, _cache_last_update
    async with _cache_lock:
        filepath = get_data_path(RELAYS_FILE)
        if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
            _LOGGER.warning(f"Файл {filepath} не существует или пуст, кеш не обновлён")
            await fetch_and_update_relays_from_api()
            return
        try:
            _relays_cache = load_relays_from_file()
            _cache_last_update = asyncio.get_event_loop().time()
            _LOGGER.info(f"[Кеш] Обновлены данные реле, записей: {len(_relays_cache)}")
        except json.JSONDecodeError as e:
            _LOGGER.error(f"Ошибка декодирования JSON в {filepath}: {e}")
            await fetch_and_update_relays_from_api()


async def fetch_and_update_relays_from_api():
    """Запрашивает свежие данные реле через API и сохраняет в relays.json внутри data/."""
    token_info = get_token_from_file(get_data_path(TOKEN_FILE))
    token = token_info.get("token")
    if not token:
        _LOGGER.error("[API] Токен не найден, невозможно обновить relays.json")
        return False
    try:
        async with aiohttp.ClientSession() as session:
            await get_relay_data(session, token, save_path=get_data_path(RELAYS_FILE))
        await refresh_relays_cache()
        return True
    except APIError as e:
        _LOGGER.error(f"[API] Ошибка при обновлении relays.json: {e}")
        return False


async def update_relays_periodically(interval_seconds=1800):
    while True:
        await asyncio.sleep(interval_seconds)
        await fetch_and_update_relays_from_api()


def get_relay_info(uuid: str):
    return _relays_cache.get(uuid)


try:
    _relays_cache = load_relays_from_file()
except FileNotFoundError:
    _LOGGER.warning("Предупреждение: relays.json не найден при старте, кеш пуст")
    _relays_cache = {}

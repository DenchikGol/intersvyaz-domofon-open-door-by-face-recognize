import logging
import os
from pathlib import Path

import aiohttp

from config.config import (
    CAMERAS_UUID_FILE,
    PASSWORD,
    RELAYS_FILE,
    TOKEN_FILE,
    USERNAME,
)
from core.auth import (
    get_relay_data,
    get_token,
    get_token_from_file,
    write_token_to_file,
)
from core.camera import create_camera_uuid_list
from utils.path_utils import get_data_path

_LOGGER = logging.getLogger(__name__)


def important_files_exists() -> list[str]:
    """Проверяет наличие необходимых файлов, возвращает список отсутствующих (по имени)."""
    required_files = [RELAYS_FILE, TOKEN_FILE, CAMERAS_UUID_FILE]
    needed = []
    for f in required_files:
        if not Path(get_data_path(f)).exists():
            needed.append(f)
    return needed


async def take_needed_files(needed_files: list[str]) -> None:
    """Скачивает недостающие файлы через API и создаёт их в папке data."""
    async with aiohttp.ClientSession() as sess:
        if TOKEN_FILE in needed_files:
            token_data = await get_token(
                session=sess,
                username=USERNAME,
                password=PASSWORD,
            )
            write_token_to_file(token_data, get_data_path(TOKEN_FILE))

        token_info = get_token_from_file(get_data_path(TOKEN_FILE))
        token = token_info["token"]

        if RELAYS_FILE in needed_files:
            await get_relay_data(
                session=sess,
                token=token,
                save_path=get_data_path(RELAYS_FILE),
            )

        if CAMERAS_UUID_FILE in needed_files:
            uuids = create_camera_uuid_list(filepath=get_data_path(RELAYS_FILE))
            if uuids:
                with open(get_data_path(CAMERAS_UUID_FILE), "w") as f:  # noqa: ASYNC230
                    f.writelines(uid + "\n" for uid in uuids)
                _LOGGER.info(f"Создан {CAMERAS_UUID_FILE} с {len(uuids)} UUID")
            else:
                _LOGGER.warning("Не найдено подходящих камер в relays.json")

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

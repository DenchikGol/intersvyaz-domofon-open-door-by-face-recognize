import asyncio
import logging
import os
import sys

from core.camera import (
    fetch_and_update_relays_from_api,
    get_camera_uuid_list,
    update_relays_periodically,
)
from core.face_processor import process_camera
from utils.utils import important_files_exists, take_needed_files

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/system.log", encoding="utf-8"),
    ],
)

_LOGGER = logging.getLogger(__name__)


async def main():
    needed = important_files_exists()
    if needed:
        _LOGGER.warning(f"Отсутствуют файлы: {needed}. Получаем их через API...")
        await take_needed_files(needed)

    await fetch_and_update_relays_from_api()

    uuids = get_camera_uuid_list()
    if not uuids:
        _LOGGER.error("Нет UUID для обработки. Проверьте файл important_cameras.txt")
        return

    _LOGGER.info(f"Запуск обработки {len(uuids)} камер:")
    for uid in uuids:
        _LOGGER.info(f"  - {uid}")

    tasks = [asyncio.create_task(process_camera(uid)) for uid in uuids]
    refresh_task = asyncio.create_task(update_relays_periodically(1800))

    try:
        await asyncio.gather(*tasks, refresh_task)
    except KeyboardInterrupt:
        _LOGGER.info("\nОстановка по запросу пользователя")
        for t in tasks:
            t.cancel()
        refresh_task.cancel()
        await asyncio.gather(*tasks, refresh_task, return_exceptions=True)
        _LOGGER.info("Все задачи остановлены")


if __name__ == "__main__":
    asyncio.run(main())

import asyncio
import logging
import os
import sys
import time

from config.config import CAMERAS_UUID_FILE, PASSWORD, RECONNECT_DELAY, USERNAME
from core.camera import (
    fetch_and_update_relays_from_api,
    get_camera_uuid_list,
    get_relay_info,
    update_relays_periodically,
)
from core.face_processor import cleanup_old_captures, process_camera
from core.face_recognizer import FaceRecognizer
from utils.utils import (
    important_files_exists,
    refresh_cameras_list_from_group,
    take_needed_files,
)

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


async def run_camera(uuid: str, face_recognizer: FaceRecognizer) -> None:
    """Супервизор камеры: перезапускает обработку при неожиданных ошибках."""
    delay = RECONNECT_DELAY
    while True:
        started = time.monotonic()
        try:
            await process_camera(uuid, face_recognizer)
        except asyncio.CancelledError:
            raise
        except Exception:
            _LOGGER.exception(f"[{uuid}] Неожиданная ошибка обработки камеры")
        if time.monotonic() - started > 60:
            delay = RECONNECT_DELAY
        _LOGGER.warning(f"[{uuid}] Перезапуск обработки через {delay} сек")
        await asyncio.sleep(delay)
        delay = min(delay * 2, 60.0)


async def main():
    if not USERNAME or not PASSWORD:
        _LOGGER.warning(
            "INTERSVYAZ_USERNAME/INTERSVYAZ_PASSWORD не заданы — "
            "обновление токена будет недоступно"
        )

    needed = important_files_exists()
    if needed:
        _LOGGER.warning(f"Отсутствуют файлы: {needed}. Получаем их через API...")
        await take_needed_files(needed)
    else:
        await fetch_and_update_relays_from_api()

    if CAMERAS_UUID_FILE not in needed:
        await refresh_cameras_list_from_group()

    uuids = get_camera_uuid_list()
    if not uuids:
        _LOGGER.error("Нет UUID для обработки. Проверьте файл important_cameras.txt")
        return

    missing_relays = [uid for uid in uuids if get_relay_info(uid) is None]
    if missing_relays:
        _LOGGER.warning(
            "Камеры отсутствуют в relays.json (дверь по ним открыть нельзя): "
            + ", ".join(missing_relays)
        )

    cleanup_old_captures()

    face_recognizer = FaceRecognizer()
    face_recognizer.load_known_faces()

    _LOGGER.info(f"Запуск обработки {len(uuids)} камер:")
    for uid in uuids:
        _LOGGER.info(f"  - {uid}")

    tasks = [asyncio.create_task(run_camera(uid, face_recognizer)) for uid in uuids]
    refresh_task = asyncio.create_task(update_relays_periodically(1800))

    try:
        await asyncio.gather(*tasks, refresh_task)
    finally:
        for t in tasks:
            t.cancel()
        refresh_task.cancel()
        await asyncio.gather(*tasks, refresh_task, return_exceptions=True)
        _LOGGER.info("Все задачи остановлены")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        _LOGGER.info("Остановка по запросу пользователя")

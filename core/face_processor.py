import asyncio
import logging
import os
import time
from datetime import datetime, timezone

import cv2
import numpy as np

from config.config import (
    ACTION_COOLDOWN,
    CAPTURE_DIR,
    CONFIRM_FRAMES,
)
from core.camera import get_camera_stream_url_from_uuid, get_relay_info
from core.door import send_command_to_open_door_with_timeout
from core.exceptions import CameraStreamError
from core.face_recognizer import FaceRecognizer
from utils.path_utils import get_data_path

_LOGGER = logging.getLogger(__name__)

face_recognizer = FaceRecognizer()
face_recognizer.load_known_faces()


async def save_capture(frame: np.ndarray, camera_uuid: str) -> None:
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filename = f"{camera_uuid}_{timestamp}.jpg"
    capture_folder = get_data_path(CAPTURE_DIR)
    filepath = os.path.join(capture_folder, filename)
    await asyncio.to_thread(cv2.imwrite, filepath, frame)
    _LOGGER.info(f"[{camera_uuid}] Сохранён кадр: {filepath}")


async def read_frame(stdout: asyncio.StreamReader, frame_size: int) -> bytes:
    buffer = bytearray()
    while len(buffer) < frame_size:
        chunk = await stdout.read(4096)
        if not chunk:
            raise asyncio.IncompleteReadError(bytes(buffer), frame_size)
        buffer.extend(chunk)
    return bytes(buffer[:frame_size])


async def process_camera(uuid: str) -> None:
    stream_url = get_camera_stream_url_from_uuid(uuid)
    width, height = 640, 360
    frame_size = width * height * 3
    consecutive_frames = 0
    cooldown_until = 0.0

    _LOGGER.info(f"[{uuid}] Запуск обработки потока")

    while True:
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file,http,https,tcp,tls,crypto",
            "-allowed_extensions",
            "ALL",
            "-i",
            stream_url,
            "-vf",
            f"scale={width}:{height}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-r",
            "5",
            "pipe:1",
        ]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        if proc.stdout is None:
            _LOGGER.warning(f"[{uuid}] Не удалось получить stdout процесса")
            await asyncio.sleep(5)
            continue

        try:
            while True:
                raw = await read_frame(proc.stdout, frame_size)
                img = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))

                rgb_frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                faces = await asyncio.to_thread(face_recognizer.app.get, rgb_frame)

                if not faces:
                    consecutive_frames = 0
                    continue
                found = False
                best_name = None
                best_score = 0.0
                for face in faces:
                    is_match, name, score = face_recognizer.recognize(
                        face.normed_embedding
                    )
                    if is_match and score > best_score:
                        found = True
                        best_name = name
                        best_score = score

                now = time.time()

                if found:
                    consecutive_frames += 1
                    if consecutive_frames >= CONFIRM_FRAMES and now >= cooldown_until:
                        relay_info = get_relay_info(uuid)
                        if relay_info and relay_info.get("STATUS_TEXT") == "OK":
                            open_url = relay_info["LINKS"]["open"]
                            relay_id = relay_info["RELAY_ID"]

                            task = asyncio.create_task(
                                send_command_to_open_door_with_timeout(
                                    relay_id,
                                    open_url,
                                )
                            )
                            task.add_done_callback(
                                lambda t, name=best_name, score=best_score: (
                                    _LOGGER.exception(t.exception())
                                    if t.exception()
                                    else _LOGGER.info(
                                        f"[{uuid}] Команда открытия отправлена для {name} (схожесть {score:.3f})"
                                    )
                                )
                            )
                            await save_capture(img, uuid)
                            cooldown_until = now + ACTION_COOLDOWN
                        else:
                            if relay_info:
                                status_text = relay_info.get(
                                    "STATUS_TEXT", "Неизвестная ошибка"
                                )
                                status_code = relay_info.get("STATUS_CODE", "?")
                                _LOGGER.error(
                                    f"Что-то с реле: {status_text}, код: {status_code}"
                                )
                        consecutive_frames = 0
                else:
                    consecutive_frames = 0
        except asyncio.IncompleteReadError:
            _LOGGER.warning(f"[{uuid}] Поток завершён, переподключение через 5 сек...")
        except CameraStreamError as e:
            _LOGGER.error(f"[{uuid}] Ошибка: {e}. Переподключение через 5 сек...")
        finally:
            proc.kill()
            await proc.wait()
            if proc.returncode != 0 and proc.returncode is not None:
                _LOGGER.error(f"[{uuid}] FFmpeg завершился с кодом {proc.returncode}")
        await asyncio.sleep(5)

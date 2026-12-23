import asyncio
import logging
import os
import tempfile
import time
from collections import deque
from datetime import datetime, timezone

import cv2
import numpy as np

from config.config import (
    ACTION_COOLDOWN,
    CAPTURE_DIR,
    CAPTURE_RETENTION_DAYS,
    CONFIRM_FRAMES,
    CONFIRM_WINDOW,
    FRAME_READ_TIMEOUT,
    RECONNECT_DELAY,
)
from core.camera import get_camera_stream_url_from_uuid, get_relay_info
from core.door import send_command_to_open_door_with_timeout
from core.exceptions import CameraStreamError
from core.face_recognizer import FaceRecognizer
from utils.path_utils import get_data_path

_LOGGER = logging.getLogger(__name__)


async def save_capture(frame: np.ndarray, camera_uuid: str) -> None:
    timestamp = datetime.now(tz=timezone.utc).strftime("%Y%m%d_%H%M%S_%f")[:-3]
    filename = f"{camera_uuid}_{timestamp}.jpg"
    capture_folder = get_data_path(CAPTURE_DIR)
    os.makedirs(capture_folder, exist_ok=True)
    filepath = os.path.join(capture_folder, filename)
    await asyncio.to_thread(cv2.imwrite, filepath, frame)
    try:
        os.chmod(filepath, 0o600)
    except OSError:
        pass
    _LOGGER.info(f"[{camera_uuid}] Сохранён кадр: {filepath}")


def cleanup_old_captures(days: int = CAPTURE_RETENTION_DAYS) -> int:
    """Удаляет старые кадры открытий, чтобы не забивать диск."""
    if days <= 0:
        return 0
    capture_folder = get_data_path(CAPTURE_DIR)
    if not os.path.isdir(capture_folder):
        return 0
    cutoff = time.time() - days * 86400
    removed = 0
    for entry in os.scandir(capture_folder):
        if not entry.is_file():
            continue
        try:
            if entry.stat().st_mtime < cutoff:
                os.unlink(entry.path)
                removed += 1
        except OSError as e:
            _LOGGER.warning(f"Не удалось удалить старый кадр {entry.path}: {e}")
    if removed:
        _LOGGER.info(f"Удалено старых кадров: {removed}")
    return removed


async def read_frame(stdout: asyncio.StreamReader, frame_size: int) -> bytes:
    buffer = bytearray()
    while len(buffer) < frame_size:
        chunk = await stdout.read(4096)
        if not chunk:
            raise asyncio.IncompleteReadError(bytes(buffer), frame_size)
        buffer.extend(chunk)
    return bytes(buffer[:frame_size])


def _on_open_done(task: asyncio.Task, camera_uuid: str, name: str, score: float):
    if task.cancelled():
        _LOGGER.warning(f"[{camera_uuid}] Открытие отменено для {name}")
        return
    exc = task.exception()
    if exc is not None:
        _LOGGER.error(f"[{camera_uuid}] Ошибка открытия для {name}: {exc}")
        return
    if task.result():
        _LOGGER.info(
            f"[{camera_uuid}] Дверь открыта для {name} (схожесть {score:.3f})"
        )
    else:
        _LOGGER.error(
            f"[{camera_uuid}] Не удалось открыть дверь для {name} "
            f"(схожесть {score:.3f})"
        )


def _read_stderr_tail(stderr_file, limit: int = 1000) -> str:
    try:
        stderr_file.seek(0)
        data = stderr_file.read()
        return data[-limit:].decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


class MatchConfirmation:
    """Подтверждает человека по числу совпадений в скользящем окне кадров."""

    def __init__(
        self,
        required_frames: int = CONFIRM_FRAMES,
        window_frames: int = CONFIRM_WINDOW,
    ):
        if required_frames <= 0:
            raise ValueError("required_frames должно быть > 0")
        if window_frames < required_frames:
            raise ValueError("window_frames не может быть меньше required_frames")
        self.required_frames = required_frames
        self.window_frames = window_frames
        self.history: deque[str | None] = deque(maxlen=window_frames)
        self.frames = 0
        self.name = None

    def reset(self) -> None:
        self.history.clear()
        self.frames = 0
        self.name = None

    def update(self, name: str | None) -> bool:
        if name is not None and self.name is not None and name != self.name:
            self.history.clear()
        self.history.append(name)
        if name is not None:
            self.name = name
        if self.name is None:
            self.frames = 0
            return False
        self.frames = sum(1 for item in self.history if item == self.name)
        return self.frames >= self.required_frames


def build_ffmpeg_command(stream_url: str, width: int = 640, height: int = 360):
    return [
        "ffmpeg",
        "-loglevel",
        "error",
        "-re",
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


async def process_camera(uuid: str, face_recognizer: FaceRecognizer) -> None:
    stream_url = get_camera_stream_url_from_uuid(uuid)
    width, height = 640, 360
    frame_size = width * height * 3
    confirmation = MatchConfirmation()
    cooldown_until = 0.0
    last_face_log = 0.0

    _LOGGER.info(f"[{uuid}] Запуск обработки потока")

    while True:
        cmd = build_ffmpeg_command(stream_url, width, height)
        stderr_file = tempfile.TemporaryFile()
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=stderr_file,
        )
        if proc.stdout is None:
            _LOGGER.warning(f"[{uuid}] Не удалось получить stdout процесса")
            stderr_file.close()
            await asyncio.sleep(RECONNECT_DELAY)
            continue

        try:
            while True:
                raw = await asyncio.wait_for(
                    read_frame(proc.stdout, frame_size),
                    timeout=FRAME_READ_TIMEOUT,
                )
                img = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))

                # InsightFace ожидает BGR-кадр (как после cv2.imread) и сам
                # делает внутренний swapRB.
                faces = await asyncio.to_thread(face_recognizer.analyze, img)

                found = False
                best_name = None
                best_score = 0.0
                face_details = []
                for face in faces:
                    width_f = float(face.bbox[2] - face.bbox[0])
                    height_f = float(face.bbox[3] - face.bbox[1])
                    det_score = getattr(face, "det_score", 0.0) or 0.0
                    if not face_recognizer.is_face_acceptable(face):
                        face_details.append(
                            f"отклонено (size={min(width_f, height_f):.0f}, "
                            f"det={det_score:.2f})"
                        )
                        continue
                    is_match, name, score = face_recognizer.recognize(
                        face.normed_embedding
                    )
                    face_details.append(
                        f"size={min(width_f, height_f):.0f}, "
                        f"det={det_score:.2f}, score={score:.3f}"
                        + (f", match={name}" if is_match else "")
                    )
                    if is_match and score > best_score:
                        found = True
                        best_name = name
                        best_score = score

                now = time.time()
                if faces and not found and now - last_face_log >= 5.0:
                    _LOGGER.info(
                        f"[{uuid}] Лица есть, совпадения нет: "
                        + "; ".join(face_details)
                    )
                    last_face_log = now
                if found and confirmation.name != best_name:
                    _LOGGER.info(
                        f"[{uuid}] Кандидат {best_name}, схожесть {best_score:.3f}"
                    )
                confirmed = confirmation.update(best_name if found else None)

                if confirmed:
                    if now < cooldown_until:
                        continue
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
                            lambda t, name=best_name, score=best_score: _on_open_done(
                                t, uuid, name, score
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
                    confirmation.reset()
        except asyncio.TimeoutError:
            _LOGGER.warning(
                f"[{uuid}] Нет кадров {FRAME_READ_TIMEOUT} сек, "
                "переподключение..."
            )
        except asyncio.IncompleteReadError:
            _LOGGER.warning(
                f"[{uuid}] Поток завершён, переподключение через "
                f"{RECONNECT_DELAY} сек..."
            )
        except CameraStreamError as e:
            _LOGGER.error(
                f"[{uuid}] Ошибка: {e}. Переподключение через {RECONNECT_DELAY} сек..."
            )
        finally:
            if proc.returncode is None:
                proc.kill()
            await proc.wait()
            if proc.returncode not in (0, None):
                tail = _read_stderr_tail(stderr_file)
                _LOGGER.error(
                    f"[{uuid}] FFmpeg завершился с кодом {proc.returncode}"
                    + (f": {tail}" if tail else "")
                )
            stderr_file.close()
        await asyncio.sleep(RECONNECT_DELAY)

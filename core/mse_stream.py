"""Клиент WebSocket MSE-потока камер Интерсвязь.

Протокол повторяет mse-player со старого сайта:
- после подключения сервер присылает JSON с метаданными и init-сегментами
  дорожек (base64);
- клиент отправляет текстовую команду ``resume``;
- сервер присылает fMP4-фрагменты (``moof`` + ``mdat``), в байте 47
  которых указан id дорожки.
"""

import asyncio
import base64
import json
import logging

import aiohttp

from core.exceptions import MSEStreamError

_LOGGER = logging.getLogger(__name__)

MSE_ORIGIN = "https://old-stream.is74.ru"
_MSE_TRACK_ID_OFFSET = 47


def parse_mse_init_segment(message: str | dict) -> tuple[bytes, int]:
    """Возвращает init-сегмент видео и id его дорожки из первого сообщения MSE."""
    if isinstance(message, str):
        try:
            message = json.loads(message)
        except (TypeError, ValueError) as e:
            raise MSEStreamError(f"Некорректный JSON MSE init: {e}") from e
    if not isinstance(message, dict):
        raise MSEStreamError("MSE init не является объектом")
    tracks = message.get("tracks")
    if not isinstance(tracks, list):
        raise MSEStreamError("В MSE init нет списка дорожек")

    for track in tracks:
        if not isinstance(track, dict) or track.get("content") != "video":
            continue
        payload = track.get("payload")
        track_id = track.get("id")
        if not isinstance(payload, str) or not payload:
            raise MSEStreamError("В видеодорожке MSE нет init-сегмента")
        if track_id is None:
            raise MSEStreamError("У видеодорожки MSE нет id")
        try:
            init_segment = base64.b64decode(payload)
            track_id = int(track_id)
        except (ValueError, TypeError) as e:
            raise MSEStreamError(f"Некорректный init-сегмент MSE: {e}") from e
        if not init_segment:
            raise MSEStreamError("Пустой init-сегмент MSE")
        return init_segment, track_id

    raise MSEStreamError("В MSE init нет видеодорожки")


def mse_frame_track_id(data: bytes | bytearray | memoryview) -> int | None:
    """Id дорожки из fMP4-фрагмента MSE (байт 47, как в mse-player)."""
    if len(data) <= _MSE_TRACK_ID_OFFSET:
        return None
    return data[_MSE_TRACK_ID_OFFSET]


async def pump_mse_to_ffmpeg(
    stream_url: str,
    proc: asyncio.subprocess.Process,
    camera_uuid: str | None = None,
) -> None:
    """Читает MSE WebSocket и пишет видео-init и фрагменты в stdin ffmpeg."""
    prefix = f"[{camera_uuid}] " if camera_uuid else ""
    stdin = proc.stdin
    if stdin is None:
        raise MSEStreamError("У процесса ffmpeg нет stdin")

    video_track_id: int | None = None
    try:
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=10)
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            session.ws_connect(
                stream_url,
                headers={"Origin": MSE_ORIGIN},
                max_msg_size=0,
            ) as ws,
        ):
            async for message in ws:
                if message.type == aiohttp.WSMsgType.TEXT:
                    try:
                        payload = json.loads(message.data)
                    except (TypeError, ValueError):
                        continue
                    if (
                        video_track_id is None
                        and isinstance(payload, dict)
                        and isinstance(payload.get("tracks"), list)
                    ):
                        init_segment, video_track_id = parse_mse_init_segment(payload)
                        stdin.write(init_segment)
                        await stdin.drain()
                        await ws.send_str("resume")
                        _LOGGER.info(f"{prefix}MSE-поток готов, отправлен resume")
                    elif (
                        isinstance(payload, dict)
                        and payload.get("event") == "stream_unavailable"
                    ):
                        raise MSEStreamError("поток недоступен")
                elif message.type == aiohttp.WSMsgType.BINARY:
                    if video_track_id is None:
                        continue
                    data = message.data
                    if mse_frame_track_id(data) != video_track_id:
                        continue
                    stdin.write(data)
                    await stdin.drain()
                elif message.type == aiohttp.WSMsgType.ERROR:
                    raise MSEStreamError(f"ошибка WebSocket: {ws.exception()}")
                elif message.type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSED,
                ):
                    break
    except asyncio.CancelledError:
        raise
    except MSEStreamError:
        raise
    except (TimeoutError, aiohttp.ClientError, OSError) as e:
        raise MSEStreamError(f"ошибка MSE-потока: {e}") from e
    finally:
        try:
            stdin.close()
        except (OSError, RuntimeError):
            pass

    if video_track_id is None:
        raise MSEStreamError("не получен init-сегмент MSE")
    raise MSEStreamError("WebSocket-поток завершён")

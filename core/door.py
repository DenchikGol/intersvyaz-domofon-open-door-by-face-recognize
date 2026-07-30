import asyncio
import logging
import uuid

import aiohttp
import pyotp

from config.config import TOKEN_FILE
from core.auth import get_crm_jwt, get_token_from_file, open_door_crm, open_door_mobile
from core.exceptions import APIError
from utils.path_utils import get_data_path

_LOGGER = logging.getLogger(__name__)


def generate_TOTP_code(relay_data: dict) -> str | None:
    totp_options = relay_data.get("TOTP_OPTIONS")
    if not totp_options:
        return None
    secret = totp_options["value"]["secret"]
    period = totp_options["value"]["period"]
    digits = totp_options["value"]["digits"]
    totp = pyotp.TOTP(s=secret, digits=digits, interval=period)
    return totp.now()


async def send_command_to_open_door(relay_id: str, open_url: str, crm: bool = False):
    async with aiohttp.ClientSession() as session:
        token_info = get_token_from_file(get_data_path(TOKEN_FILE))
        token = token_info["token"]
        profile_id = token_info.get("profile_id")
        user_id = token_info.get("user_id")

        if not crm:
            await open_door_mobile(session, token, relay_id)
            return

        if not profile_id or not user_id:
            _LOGGER.error(
                "Для открытия через CRM нужны profile_id и user_id в файле токена"
            )
            return
        crm_jwt = await get_crm_jwt(
            session=session,
            access_token=token,
            profile_id=profile_id,
            user_id=user_id,
            device_id=uuid.uuid4().hex[:16],
        )
        await open_door_crm(session, crm_jwt, open_url)


async def send_command_to_open_door_with_timeout(
    relay_id: str,
    open_url: str,
    crm: bool = False,
    timeout: int = 10,
):
    """Отправляет команду открытия с таймаутом, не блокирует вызывающий код."""
    try:
        await asyncio.wait_for(
            send_command_to_open_door(relay_id, open_url, crm),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        _LOGGER.warning(f"[{relay_id}] Таймаут при открытии двери")
    except APIError as e:
        _LOGGER.error(f"[{relay_id}] Ошибка при открытии: {e}")

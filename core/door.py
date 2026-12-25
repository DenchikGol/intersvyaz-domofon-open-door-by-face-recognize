import asyncio
import logging
import uuid

import aiohttp
from pyotp.totp import TOTP

from config.config import TOKEN_FILE
from core.auth import get_crm_jwt, open_door_crm, open_door_mobile
from core.exceptions import APIError
from core.http_retry import get_retry_client
from utils.path_utils import get_data_path
from utils.utils import get_json_data

_LOGGER = logging.getLogger(__name__)


def generate_TOTP_code(relay_data: dict) -> str | None:
    totp_options = relay_data.get("TOTP_OPTIONS")
    if not totp_options:
        return None
    secret = totp_options["value"]["secret"]
    period = totp_options["value"]["period"]
    digits = totp_options["value"]["digits"]
    totp = TOTP(s=secret, digits=digits, interval=period)
    return totp.now()


async def send_command_to_open_door(
    relay_id: str, open_url: str, crm: bool = False
) -> bool:
    async with aiohttp.ClientSession() as session:
        client = get_retry_client(session)
        token_info = get_json_data(get_data_path(TOKEN_FILE))
        token = token_info["token"]
        profile_id = token_info.get("profile_id")
        user_id = token_info.get("user_id")

        if not crm:
            return await open_door_mobile(client, token, relay_id)

        if not profile_id or not user_id:
            _LOGGER.error(
                "Для открытия через CRM нужны profile_id и user_id в файле токена"
            )
            return False
        crm_jwt = await get_crm_jwt(
            client=client,
            access_token=token,
            profile_id=profile_id,
            user_id=user_id,
            device_id=uuid.uuid4().hex[:16],
        )
        return await open_door_crm(client, crm_jwt, open_url)


async def send_command_to_open_door_with_timeout(
    relay_id: str,
    open_url: str,
    crm: bool = False,
    timeout: int = 10,
) -> bool:
    """Отправляет команду открытия с таймаутом, не блокирует вызывающий код."""
    try:
        return await asyncio.wait_for(
            send_command_to_open_door(relay_id, open_url, crm),
            timeout=timeout,
        )
    except TimeoutError:
        _LOGGER.warning(f"[{relay_id}] Таймаут при открытии двери")
        return False
    except APIError as e:
        _LOGGER.error(f"[{relay_id}] Ошибка при открытии: {e}")
        return False

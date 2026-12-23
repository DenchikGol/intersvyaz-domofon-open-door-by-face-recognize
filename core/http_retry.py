from aiohttp import ClientSession
from aiohttp_retry import ExponentialRetry, RetryClient

from config.config import RETRIES

DEFAULT_RETRY_OPTIONS = ExponentialRetry(
    attempts=RETRIES,
    start_timeout=1,
    max_timeout=10,
    statuses={500, 502, 503, 504, 408, 429},
)


def get_retry_client(session: ClientSession) -> RetryClient:
    """
    Создаёт RetryClient для уже открытой aiohttp-сессии.

    Создавайте клиент один раз на сессию и передавайте его аргументом `client`
    в функции API. Не используйте сам RetryClient как async-контекст-менеджер:
    его __aexit__ закрывает переданную сессию. Сессией владеет вызывающий код
    через `async with ClientSession()`.
    """
    return RetryClient(session, retry_options=DEFAULT_RETRY_OPTIONS)

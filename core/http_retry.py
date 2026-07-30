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
    Возвращает RetryClient с предустановленными настройками.
    Все запросы через этот клиент будут автоматически повторяться при ошибках.
    """
    return RetryClient(session, retry_options=DEFAULT_RETRY_OPTIONS)

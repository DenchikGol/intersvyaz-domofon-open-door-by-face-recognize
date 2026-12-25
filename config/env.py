import os
from pathlib import Path


def load_dotenv(path: str | os.PathLike | None = None) -> None:
    """Загружает простые пары KEY=VALUE из .env в os.environ.

    Уже заданные переменные окружения не перезаписываются, поэтому
    системные настройки имеют приоритет над файлом.
    """
    env_path = Path(path or os.getenv("INTERSVYAZ_ENV_FILE", ".env"))
    if not env_path.is_file():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)

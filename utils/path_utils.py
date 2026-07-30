from pathlib import Path

from config.config import BASE_DATA_DIR


def get_data_path(filename: str) -> str:
    """Возвращает полный путь к файлу внутри папки BASE_DATA_DIR."""
    return str(Path(BASE_DATA_DIR) / filename)

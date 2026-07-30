"""Кастомные исключения для проекта."""


class APIError(Exception):
    """Ошибка при выполнении запроса к внешнему API."""


class CameraStreamError(Exception):
    """Ошибка видеопотока с камеры."""

"""Кастомные исключения для проекта."""


class APIError(Exception):
    """Ошибка при выполнении запроса к внешнему API."""


class CameraStreamError(Exception):
    """Ошибка видеопотока с камеры."""


class MSEStreamError(CameraStreamError):
    """Ошибка работы с MSE-потоком камеры."""

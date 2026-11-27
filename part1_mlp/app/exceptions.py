"""Ошибки учебного приложения."""


class PracticeError(Exception):
    """Базовая ошибка приложения."""


class InvalidLayerSizeError(PracticeError):
    """Некорректный размер слоя."""


class MismatchedDataError(PracticeError):
    """Некорректные данные или размерности."""


class InputError(PracticeError):
    """Некорректный ввод пользователя."""


class FileError(PracticeError):
    """Ошибка чтения или записи файла."""

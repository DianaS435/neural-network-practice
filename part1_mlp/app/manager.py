"""Загрузка CSV и стандартизация без утечки тестовых данных."""
import csv
from pathlib import Path

import numpy as np

from .exceptions import FileError, MismatchedDataError


class DatasetManager:
    """Управляет числовым CSV с целевой переменной в последнем столбце."""

    def load(self, path, test_ratio=0.25, seed=42):
        """Прочитать path, разделить по test_ratio и стандартизировать.

        seed задает воспроизводимое перемешивание. Возвращает self.
        """
        try:
            with Path(path).open(encoding='utf-8-sig', newline='') as file:
                rows = list(csv.reader(file))
            values = np.asarray(rows[1:], dtype=float)
        except (OSError, ValueError, csv.Error) as error:
            raise FileError(str(error)) from error
        if (values.ndim != 2 or len(values) < 2 or values.shape[1] < 2
                or len(rows[0]) != values.shape[1]
                or not np.isfinite(values).all() or not 0 < test_ratio < 1):
            raise MismatchedDataError('Некорректный CSV или доля теста')
        if not np.isin(values[:, -1], [0, 1]).all():
            raise MismatchedDataError('Целевая переменная должна быть 0/1')
        order = np.random.default_rng(seed).permutation(len(values))
        test_count = max(1, min(len(values) - 1,
                                round(len(values) * test_ratio)))
        test, train = values[order[:test_count]], values[order[test_count:]]
        self.mean = train[:, :-1].mean(axis=0)
        self.scale = train[:, :-1].std(axis=0)
        self.scale[self.scale == 0] = 1
        self.train_x = self.transform(train[:, :-1])
        self.test_x = self.transform(test[:, :-1])
        self.train_y = train[:, -1:]
        self.test_y = test[:, -1:]
        return self

    def transform(self, features):
        """Стандартизировать features статистиками обучающей выборки."""
        values = np.asarray(features, dtype=float)
        if values.ndim != 2 or values.shape[1] != len(self.mean):
            raise MismatchedDataError('Количество признаков не совпадает')
        return (values - self.mean) / self.scale

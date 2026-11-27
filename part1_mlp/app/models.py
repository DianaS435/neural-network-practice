"""Полносвязная сеть для бинарной классификации."""
import json
from pathlib import Path

import numpy as np

from .exceptions import (FileError, InputError, InvalidLayerSizeError,
                         MismatchedDataError)


class NeuralNetwork:
    """Сеть с одним скрытым слоем и сигмоидой на выходе.

    input_size, hidden_size: число входов и скрытых нейронов.
    output_size: один бинарный выход; activation: sigmoid или relu.
    seed: начальное состояние генератора случайных чисел.
    """

    def __init__(self, input_size, hidden_size, output_size=1,
                 activation='sigmoid', seed=42):
        if input_size < 1 or hidden_size < 1 or output_size != 1:
            raise InvalidLayerSizeError('Размеры > 0, выходов ровно 1')
        if activation not in ('sigmoid', 'relu'):
            raise InputError('Активация: sigmoid или relu')
        self.sizes = (input_size, hidden_size, output_size)
        self.activation = activation
        self.rng = np.random.default_rng(seed)
        self.weights1 = self.rng.normal(0, 1 / np.sqrt(input_size),
                                        (input_size, hidden_size))
        self.weights2 = self.rng.normal(0, 1 / np.sqrt(hidden_size),
                                        (hidden_size, output_size))
        self.bias1 = np.zeros((1, hidden_size))
        self.bias2 = np.zeros((1, output_size))
        self.history = []

    @staticmethod
    def sigmoid(values):
        """Вернуть сигмоиду массива values."""
        return 1 / (1 + np.exp(-np.clip(values, -500, 500)))

    def forward(self, features):
        """Вернуть скрытые активации и вероятности для features."""
        features = np.asarray(features, dtype=float)
        if (features.ndim != 2 or features.shape[1] != self.sizes[0]
                or not np.isfinite(features).all()):
            raise MismatchedDataError('Неверные входные признаки')
        hidden_linear = features @ self.weights1 + self.bias1
        hidden = (self.sigmoid(hidden_linear) if self.activation == 'sigmoid'
                  else np.maximum(0, hidden_linear))
        output = self.sigmoid(hidden @ self.weights2 + self.bias2)
        return hidden, output

    def train(self, features, targets, rate, epochs, batch_size):
        """Обучить на features/targets; rate, epochs, batch_size — параметры.

        Возвращает историю средней квадратичной ошибки по эпохам.
        """
        features = np.asarray(features, dtype=float)
        targets = np.asarray(targets, dtype=float).reshape(-1, 1)
        self.forward(features)
        if (len(features) != len(targets) or not len(features)
                or not np.isin(targets, [0, 1]).all()):
            raise MismatchedDataError('Ожидаются бинарные цели 0/1')
        if not np.isfinite(rate) or rate <= 0 or epochs < 1 or batch_size < 1:
            raise InputError('Параметры обучения должны быть положительными')
        self.history = []
        for epoch in range(epochs):
            order = self.rng.permutation(len(features))
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
                batch, labels = features[indices], targets[indices]
                hidden, output = self.forward(batch)
                delta2 = 2 * (output - labels) * output * (1 - output)
                derivative = (hidden * (1 - hidden)
                              if self.activation == 'sigmoid'
                              else (hidden > 0).astype(float))
                delta1 = (delta2 @ self.weights2.T) * derivative
                count = len(batch)
                self.weights2 -= rate * (hidden.T @ delta2) / count
                self.bias2 -= rate * delta2.mean(axis=0, keepdims=True)
                self.weights1 -= rate * (batch.T @ delta1) / count
                self.bias1 -= rate * delta1.mean(axis=0, keepdims=True)
            error = float(np.mean((self.predict(features) - targets) ** 2))
            self.history.append(error)
            if epoch == 0 or (epoch + 1) % max(1, epochs // 5) == 0:
                print(f'Эпоха {epoch + 1}/{epochs}: ошибка {error:.6f}')
        return self.history

    def predict(self, features):
        """Вернуть вероятности класса 1 для массива features."""
        return self.forward(features)[1]

    def save(self, path):
        """Сохранить архитектуру и веса в JSON-файл path."""
        payload = {'sizes': self.sizes, 'activation': self.activation,
                   'history': self.history}
        for name in ('weights1', 'weights2', 'bias1', 'bias2'):
            payload[name] = getattr(self, name).tolist()
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(json.dumps(payload), encoding='utf-8')
        except OSError as error:
            raise FileError(str(error)) from error

    @classmethod
    def load(cls, path):
        """Вернуть сеть, восстановленную из JSON-файла path."""
        try:
            payload = json.loads(Path(path).read_text(encoding='utf-8'))
            network = cls(*payload['sizes'], activation=payload['activation'])
            for name in ('weights1', 'weights2', 'bias1', 'bias2'):
                values = np.asarray(payload[name], dtype=float)
                if (values.shape != getattr(network, name).shape
                        or not np.isfinite(values).all()):
                    raise MismatchedDataError('Повреждены веса: ' + name)
                setattr(network, name, values)
            network.history = [float(value) for value in
                               payload.get('history', [])]
            return network
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise FileError(str(error)) from error

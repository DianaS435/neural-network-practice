"""Интерактивное меню первой части."""
import numpy as np

from .exceptions import InputError, PracticeError
from .manager import DatasetManager
from .models import NeuralNetwork


def main():
    """Запустить меню, возвращает None при выходе."""
    network = None
    dataset = None
    while True:
        print('\n1 Создать сеть | 2 Загрузить CSV | 3 Обучить')
        print('4 Предсказание | 5 Веса | 6 История ошибки | 7 Выход')
        try:
            choice = input('Выбор: ').strip()
            if choice == '7':
                break
            if choice == '1':
                network = NeuralNetwork(int(input('Входов: ')),
                                        int(input('Скрытых нейронов: ')),
                                        int(input('Выходов (1): ')),
                                        input('sigmoid/relu: ').strip())
                print('Сеть создана:', network.sizes, network.activation)
            elif choice == '2':
                candidate = DatasetManager().load(input('Путь к CSV: '),
                                                  float(input('Доля теста: ')))
                dataset = candidate
                print('Данные загружены. Train:', dataset.train_x.shape,
                      'Test:', dataset.test_x.shape)
            elif choice in ('3', '4', '6'):
                if network is None:
                    raise InputError('Сначала создайте или загрузите сеть')
                if choice in ('3', '4') and dataset is None:
                    raise InputError('Сначала загрузите CSV')
                if choice == '3':
                    network.train(dataset.train_x, dataset.train_y,
                                  float(input('Скорость обучения: ')),
                                  int(input('Эпох: ')), int(input('Батч: ')))
                    print('Обучение завершено')
                elif choice == '4':
                    mode = input('1 — тест, 2 — ручной ввод: ')
                    if mode == '1':
                        probabilities = network.predict(dataset.test_x)
                        for probability, target in zip(probabilities,
                                                       dataset.test_y):
                            print(f'Вероятность {probability[0]:.4f}; '
                                  f'класс {int(probability[0] >= 0.5)}; '
                                  f'цель {int(target[0])}')
                    elif mode == '2':
                        values = [float(value) for value in
                                  input('Признаки через пробел: ').split()]
                        probability = network.predict(
                            dataset.transform([values]))[0, 0]
                        print(f'Вероятность {probability:.4f}; '
                              f'класс {int(probability >= 0.5)}')
                    else:
                        raise InputError('Выберите 1 или 2')
                else:
                    if not network.history:
                        raise InputError('История пока пуста')
                    for index in np.linspace(0, len(network.history) - 1,
                                             min(10, len(network.history)),
                                             dtype=int):
                        error = network.history[index]
                        width = max(1, round(40 * error /
                                             max(network.history)))
                        print(f'{index + 1:4} {error:.6f} ' + '#' * width)
            elif choice == '5':
                mode = input('1 — сохранить, 2 — загрузить: ')
                path = input('Путь к JSON: ')
                if mode == '1' and network is not None:
                    network.save(path)
                    print('Веса сохранены:', path)
                elif mode == '2':
                    network = NeuralNetwork.load(path)
                    print('Веса загружены:', path)
                else:
                    raise InputError('Нет сети или неверный режим')
            else:
                raise InputError('Выберите пункт 1–7')
        except ValueError as error:
            print('Ошибка ввода:', InputError(str(error)))
        except PracticeError as error:
            print('Ошибка:', error)
        except (EOFError, KeyboardInterrupt):
            print('\nВыход')
            break


if __name__ == '__main__':
    main()

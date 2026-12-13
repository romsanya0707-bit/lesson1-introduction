import torch


def task_1_1():
    """1.1 Создание тензоров."""
    rand_mat = torch.rand(3, 4)                 # Случайные числа от 0 до 1
    zero_mat = torch.zeros(2, 3, 4)             # Заполнен нулями
    one_mat = torch.ones(5, 5)                  # Заполнен единицами
    num_mat = torch.arange(16).reshape(4, 4)    # Числа от 0 до 15

    print("Случайный 3x4:\n", rand_mat)
    print("Нули 2x3x4:\n", zero_mat)
    print("Единицы 5x5:\n", one_mat)
    print("Числа 0..15 (4x4):\n", num_mat, "\n")


def task_1_2():
    """1.2 Операции с тензорами."""
    m1 = torch.randn(3, 4)
    m2 = torch.randn(4, 3)

    # Проверка размеров
    assert m1.shape == (3, 4) and m2.shape == (4, 3), "Неверные размеры матриц"

    m1_t = m1.T                 # Транспонирование m1
    mult_mat = m1 @ m2          # Матричное умножение
    elem_mat = m1 * m2.T        # Поэлементное умножение
    total = m1.sum()            # Сумма всех элементов m1

    print("Транспонированный m1:\n", m1_t)
    print("Матричное умножение:\n", mult_mat)
    print("Поэлементное умножение:\n", elem_mat)
    print("Сумма элементов m1:", total.item(), "\n")


def task_1_3():
    """1.3 Индексация и срезы."""
    box = torch.arange(125).reshape(5, 5, 5)
    assert box.shape == (5, 5, 5), "Ожидается размер 5x5x5"

    first_row = box[0, 0, :]        # Первая строка
    last_col = box[:, :, -1]        # Последний столбец
    center = box[2, 1:3, 1:3]       # Подматрица 2x2 из центра
    evens = box[::2, ::2, ::2]      # Элементы с чётными индексами

    print("Первая строка:\n", first_row)
    print("Последний столбец:\n", last_col)
    print("Центр 2x2:\n", center)
    print("Чётные индексы:\n", evens, "\n")


def task_1_4():
    """1.4 Работа с формами."""
    line = torch.arange(24)
    assert line.numel() == 24, "В тензоре должно быть 24 элемента"

    shapes = [(2, 12), (3, 8), (4, 6), (2, 3, 4), (2, 2, 2, 3)]
    for s in shapes:
        res = line.reshape(s)
        print(f"Форма {s}:\n", res, "\n")


if __name__ == "__main__":
    task_1_1()
    task_1_2()
    task_1_3()
    task_1_4()


import time
import torch

# 3.1 Подготовка данных
def task_3_1(shape, device="cpu"):
    a = torch.randn(shape, device=device)
    b = torch.randn(shape, device=device)
    return a, b

# 3.2 Измерение времени выполнения
def task_3_2(op, a, b, device="cpu", repeats=5):
    op(a, b)  # прогрев

    if device == "cuda":
        torch.cuda.synchronize()
        t_start = torch.cuda.Event(enable_timing=True)
        t_end = torch.cuda.Event(enable_timing=True)

        t_start.record()
        for _ in range(repeats):
            op(a, b)
        t_end.record()

        torch.cuda.synchronize()
        return t_start.elapsed_time(t_end) / repeats

    start = time.perf_counter()
    for _ in range(repeats):
        op(a, b)
    return ((time.perf_counter() - start) * 1000) / repeats

# 3.3 Сравнение операций CPU и CUDA
def task_3_3():
    sizes = [
        (64, 1024, 1024),
        (128, 512, 512),
        (256, 256, 256),
    ]

    ops = [
        ("Матричное умножение", lambda a, b: a @ b),
        ("Сложение", lambda a, b: torch.add(a, b)),
        ("Умножение", lambda a, b: torch.mul(a, b)),
        ("Транспонирование", lambda a, b: a.transpose(1, 2)),
        ("Сумма элементов", lambda a, b: torch.sum(a)),
    ]

    use_gpu = torch.cuda.is_available()

    for size in sizes:
        a_cpu, b_cpu = task_3_1(size, device="cpu")
        if use_gpu:
            a_gpu, b_gpu = task_3_1(size, device="cuda")

        print(f"\nРазмер матриц: {size}")
        print(f"{'Операция':<22} | {'CPU (мс)':<10} | {'GPU (мс)':<10} | {'Ускорение'}")
        print("-" * 58)

        for name, op in ops:
            cpu_t = task_3_2(op, a_cpu, b_cpu, device="cpu")
            if use_gpu:
                gpu_t = task_3_2(op, a_gpu, b_gpu, device="cuda")
                gpu_val = f"{gpu_t:.2f}"
                speed_val = f"{cpu_t / gpu_t:.1f}x" if gpu_t > 0 else "inf"
            else:
                gpu_val = "N/A"
                speed_val = "N/A"

            print(f"{name:<22} | {cpu_t:<10.2f} | {gpu_val:<10} | {speed_val}")

if __name__ == "__main__":
    task_3_3()

# Выводы по пункту 3.4:
# 1. Сильнее всего на видеокарте ускоряется умножение матриц — там много однотипных вычислений, которые GPU считает параллельно.
# 2. Лёгкие операции вроде сложения или суммы на GPU могут оказаться даже медленнее, потому что на сам запуск задачи уходит больше времени, чем на расчёт.
# 3. Чем больше размер матриц, тем заметнее польза от видеокарты, так как её ядра загружаются на максимум.
# 4. Перекидывать тензоры между оперативкой и видеопамятью долго, поэтому лучше сразу создавать их на нужном устройстве и не гонять туда-сюда.

import torch

# 2.1 Простые вычисления с градиентами
def task_2_1():
    x = torch.tensor(1.5, requires_grad=True)
    y = torch.tensor(2.5, requires_grad=True)
    z = torch.tensor(3.5, requires_grad=True)

    f = x**2 + y**2 + z**2 + 2 * x * y * z
    f.backward()

    # Проверка по формулам производных
    dx = 2 * x.item() + 2 * y.item() * z.item()
    dy = 2 * y.item() + 2 * x.item() * z.item()
    dz = 2 * z.item() + 2 * x.item() * y.item()

    print("f =", f.item())
    print("autograd:", x.grad.item(), y.grad.item(), z.grad.item())
    print("ручной расчёт:", dx, dy, dz, "\n")

# 2.2 Градиент функции потерь MSE
def task_2_2():
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    y_true = torch.tensor([2.0, 4.0, 6.0, 8.0])

    w = torch.tensor(0.5, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)

    y_pred = w * x + b
    mse = torch.mean((y_pred - y_true) ** 2)
    mse.backward()

    print("MSE =", mse.item())
    print("w.grad =", w.grad.item(), "b.grad =", b.grad.item(), "\n")

# 2.3 Цепное правило
def task_2_3():
    x = torch.tensor(1.0, requires_grad=True)
    f = torch.sin(x**2 + 1)

    # Через autograd.grad (сохраняем граф для backward)
    grad_auto = torch.autograd.grad(f, x, retain_graph=True)[0]

    # Через backward()
    f.backward()

    print("f(x) =", f.item())
    print("autograd.grad =", grad_auto.item())
    print("backward =", x.grad.item(), "\n")


if __name__ == "__main__":
    task_2_1()
    task_2_2()
    task_2_3()




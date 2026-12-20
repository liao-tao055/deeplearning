# 4.1 多层感知机（4.1.1 隐藏层 & 4.1.2 激活函数）
# 严格复现《动手学深度学习（PyTorch版）》第4章 4.1 节代码，并补充“线性坍缩”直观验证

import torch  # 导入 PyTorch 主库
from d2l import torch as d2l  # 导入教材配套工具库 d2l 的 PyTorch 模块


def demo_linear_collapse():
    """直观验证 4.1.1：如果不加激活函数，两层线性网络会“坍缩”为单层线性网络"""
    torch.manual_seed(42)  # 固定随机种子，确保每次运行结果一致
    X = torch.randn(2, 4)  # 模拟 2 个样本，每个样本有 4 个输入特征，形状 (2, 4)
    W1 = torch.randn(4, 5)  # 第 1 层（输入 -> 隐藏层）权重矩阵，形状 (4, 5)
    b1 = torch.randn(5)  # 第 1 层偏置向量，形状 (5,)
    W2 = torch.randn(5, 3)  # 第 2 层（隐藏层 -> 输出层）权重矩阵，形状 (5, 3)
    b2 = torch.randn(3)  # 第 2 层偏置向量，形状 (3,)

    # 写法 A：老老实实算两层纯线性变换（中间不加激活函数）
    H = X @ W1 + b1  # 先算隐藏层 H = XW1 + b1，形状 (2, 5)
    O_two_layers = H @ W2 + b2  # 再算输出层 O = HW2 + b2，形状 (2, 3)

    # 写法 B：直接把两层权重合并成等效的单层参数 W_eq 和 b_eq
    W_eq = W1 @ W2  # 等效单层权重 W = W1 * W2，形状 (4, 3)
    b_eq = b1 @ W2 + b2  # 等效单层偏置 b = b1 * W2 + b2，形状 (3,)
    O_one_layer = X @ W_eq + b_eq  # 直接做一次单层线性变换 XW + b

    # 对比两种写法的最大误差（理论上只存在极小的浮点舍入误差 ~1e-6）
    max_diff = (O_two_layers - O_one_layer).abs().max().item()
    print('=== 4.1.1 线性坍缩验证 ===')
    print(f'两层无激活网络 vs 等效单层线性网络 的最大误差: {max_diff:.2e}')
    print('结论：不加非线性激活函数，叠再多层也等价于单层线性模型！\n')


def plot_activation_functions():
    """复现 4.1.2：绘制 ReLU、Sigmoid、Tanh 及其导数曲线"""
    # 生成从 -8.0 到 8.0（不含 8.0）、步长为 0.1 的等间距张量，并开启自动求导 requires_grad=True
    x = torch.arange(-8.0, 8.0, 0.1, requires_grad=True)

    # 创建 3 行 2 列的子图画布，方便把 3 个激活函数（左列）与它们的导数（右列）放在同一窗口对比
    fig, axes = d2l.plt.subplots(3, 2, figsize=(10, 8))

    # ---------------- 1. ReLU 函数及其导数 ----------------
    # ReLU(x) = max(0, x)：负数全部截断为 0，正数保持原样
    y_relu = torch.relu(x)
    # 画函数曲线（注意：requires_grad=True 的张量在传给 matplotlib 前需用 .detach() 脱离计算图）
    d2l.plot(
        x.detach(),
        y_relu.detach(),
        'x',
        'relu(x)',
        axes=axes[0, 0],
    )
    # 对向量 y_relu 求导：传入与 x 同形状的全 1 向量，相当于对 y_relu.sum() 反向传播求 dy/dx
    y_relu.backward(torch.ones_like(x), retain_graph=True)
    # 画出 ReLU 的导数曲线：x < 0 时导数为 0，x > 0 时导数恒为 1
    d2l.plot(
        x.detach(),
        x.grad.detach().clone(),  # clone() 拷贝当前梯度，防止后面清零影响绘图数据
        'x',
        'grad of relu',
        axes=axes[0, 1],
    )

    # ---------------- 2. Sigmoid 函数及其导数 ----------------
    # Sigmoid(x) = 1 / (1 + exp(-x))：把任意实数平滑挤压到 (0, 1) 区间内
    y_sigmoid = torch.sigmoid(x)
    d2l.plot(
        x.detach(),
        y_sigmoid.detach(),
        'x',
        'sigmoid(x)',
        axes=axes[1, 0],
    )
    # PyTorch 默认会累加梯度，所以在对下一个函数反向传播前，必须先清空 x.grad！
    x.grad.data.zero_()
    # 反向传播计算 sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
    y_sigmoid.backward(torch.ones_like(x), retain_graph=True)
    d2l.plot(
        x.detach(),
        x.grad.detach().clone(),
        'x',
        'grad of sigmoid',
        axes=axes[1, 1],
    )

    # ---------------- 3. Tanh 函数及其导数 ----------------
    # Tanh(x) = (1 - exp(-2x)) / (1 + exp(-2x))：把任意实数平滑挤压到 (-1, 1) 区间内（关于原点对称）
    y_tanh = torch.tanh(x)
    d2l.plot(
        x.detach(),
        y_tanh.detach(),
        'x',
        'tanh(x)',
        axes=axes[2, 0],
    )
    # 再次清空之前的梯度，避免和 sigmoid 的梯度叠加
    x.grad.data.zero_()
    # 反向传播计算 tanh'(x) = 1 - tanh^2(x)
    y_tanh.backward(torch.ones_like(x), retain_graph=True)
    d2l.plot(
        x.detach(),
        x.grad.detach().clone(),
        'x',
        'grad of tanh',
        axes=axes[2, 1],
    )

    # 打印几个代表性输入点的导数数值，直观感受“梯度饱和/梯度消失”
    print('=== 4.1.2 关键输入点处各激活函数的导数对比 ===')
    for val in [-6.0, -2.0, 0.0, 2.0, 6.0]:
        t = torch.tensor(val, requires_grad=True)
        # ReLU 导数
        torch.relu(t).backward()
        g_relu = t.grad.item()
        t.grad.zero_()
        # Sigmoid 导数
        torch.sigmoid(t).backward()
        g_sig = t.grad.item()
        t.grad.zero_()
        # Tanh 导数
        torch.tanh(t).backward()
        g_tanh = t.grad.item()
        print(f'x = {val:>4.1f} | ReLU导数: {g_relu:.4f} | Sigmoid导数: {g_sig:.6f} | Tanh导数: {g_tanh:.6f}')

    # 自动调整子图间距，避免坐标轴标签互相遮挡
    fig.tight_layout()
    # 弹出图形窗口展示 6 张对比图
    d2l.plt.show()


if __name__ == '__main__':
    demo_linear_collapse()  # 运行 4.1.1 线性坍缩验证
    plot_activation_functions()  # 运行 4.1.2 激活函数与导数可视化

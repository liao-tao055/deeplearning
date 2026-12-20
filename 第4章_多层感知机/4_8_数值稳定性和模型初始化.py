# 4.8 数值稳定性和模型初始化 —— 纯 PyTorch 核心实验版
# 不依赖 d2l、不画图，用 4 个直击本质的小实验演示：
# 1) 梯度消失  2) 梯度爆炸  3) 打破对称性  4) Xavier 与 Kaiming 初始化在 30 层深网中的方差守恒

import torch
from torch import nn


# ==================== 实验 1：梯度消失（Sigmoid 饱和区） ====================
def demo_gradient_vanishing():
    print('================ 实验 1：梯度消失（Sigmoid 导数） ================')
    x = torch.tensor([-8.0, -4.0, 0.0, 4.0, 8.0], requires_grad=True)
    y = torch.sigmoid(x)
    y.backward(torch.ones_like(x))
    for xi, yi, gi in zip(x.tolist(), y.tolist(), x.grad.tolist()):
        print(f'x = {xi:5.1f} | sigmoid(x) = {yi:.6f} | 导数 = {gi:.6f}')
    print('结论：|x| 稍微偏离 0，Sigmoid 导数就趋近于 0，多层连乘必导致梯度消失！\n')


# ==================== 实验 2：梯度爆炸（100 个随机矩阵连乘） ====================
def demo_gradient_exploding():
    print('================ 实验 2：梯度爆炸（100 个 4x4 矩阵连乘） ================')
    torch.manual_seed(42)
    M_bad = torch.normal(0, 1, size=(4, 4))
    for _ in range(100):
        # 每次乘以 std=1 的 4x4 矩阵（方差被放大 4 倍！）
        M_bad = torch.mm(M_bad, torch.normal(0, 1, size=(4, 4)))
    print(f'用 std=1.0 连乘 100 次后，元素最大绝对值: {M_bad.abs().max().item():.3e}  <-- 彻底爆炸！')

    torch.manual_seed(42)
    # 按 Xavier 尺度：std = sqrt(2 / (4 + 4)) = 0.5
    xavier_std = (2.0 / (4 + 4)) ** 0.5
    M_good = torch.normal(0, xavier_std, size=(4, 4))
    for _ in range(100):
        M_good = torch.mm(M_good, torch.normal(0, xavier_std, size=(4, 4)))
    print(f'用 Xavier(std=0.5) 连乘 100 次后，元素最大绝对值: {M_good.abs().max().item():.3e}  <-- 稳如泰山！\n')


# ==================== 实验 3：打破对称性（常数初始化 vs 随机初始化） ====================
def demo_breaking_symmetry():
    print('================ 实验 3：打破对称性（3 -> 2 -> 1 网络跑 5 步） ================')
    x = torch.tensor([[1.0, 2.0, -1.0]])
    y = torch.tensor([[3.0]])

    # 3A. 错误示范：把隐藏层 2 个神经元初始化为完全相同的常数 0.5
    net_sym = nn.Sequential(nn.Linear(3, 2, bias=False), nn.ReLU(), nn.Linear(2, 1, bias=False))
    nn.init.constant_(net_sym[0].weight, 0.5)  # 两个神经元权重完全对称
    nn.init.constant_(net_sym[2].weight, 0.5)
    opt_sym = torch.optim.SGD(net_sym.parameters(), lr=0.05)
    for _ in range(5):
        opt_sym.zero_grad()
        loss = 0.5 * ((net_sym(x) - y) ** 2).sum()
        loss.backward()
        opt_sym.step()
    print('常数初始化训练 5 步后，隐藏层 2 个神经元的权重（两行永远一模一样！）:')
    print(net_sym[0].weight.detach().numpy().round(4))

    # 3B. 正确做法：随机初始化打破对称性
    torch.manual_seed(42)
    net_rand = nn.Sequential(nn.Linear(3, 2, bias=False), nn.ReLU(), nn.Linear(2, 1, bias=False))
    opt_rand = torch.optim.SGD(net_rand.parameters(), lr=0.05)
    for _ in range(5):
        opt_rand.zero_grad()
        loss = 0.5 * ((net_rand(x) - y) ** 2).sum()
        loss.backward()
        opt_rand.step()
    print('随机初始化训练 5 步后，隐藏层 2 个神经元的权重（立刻分化出不同特征！）:')
    print(net_rand[0].weight.detach().numpy().round(4))
    print()


# ==================== 实验 4：30 层深网前向传播方差对比（Xavier vs Kaiming vs 错误尺度） ====================
def demo_deep_init_comparison():
    print('================ 实验 4：30 层深网（每层宽 256）各层输出标准差对比 ================')

    def run_30_layers(name, init_fn, use_relu=False):
        torch.manual_seed(42)
        h = torch.randn(64, 256)  # 输入标准差约为 1.0
        stds = {}
        for layer_idx in range(1, 31):
            lin = nn.Linear(256, 256, bias=False)
            init_fn(lin.weight)
            h = lin(h)
            if use_relu:
                h = torch.relu(h)
            if layer_idx in (1, 10, 20, 30):
                stds[layer_idx] = h.std().item()
        print(
            f'{name:28s} | 第1层std={stds[1]:9.4f} | 第10层std={stds[10]:10.4e} | '
            f'第20层std={stds[20]:10.4e} | 第30层std={stds[30]:10.4e}'
        )

    # 1. 无非线性（纯线性深网，对应课本 Xavier 理论假设）
    run_30_layers('无ReLU + std=0.01 (太小)', lambda w: nn.init.normal_(w, std=0.01), use_relu=False)
    run_30_layers('无ReLU + std=1.0  (太大)', lambda w: nn.init.normal_(w, std=1.0), use_relu=False)
    run_30_layers('无ReLU + Xavier (完美!)', lambda w: nn.init.xavier_normal_(w), use_relu=False)

    print('-' * 95)
    # 2. 加上 ReLU 激活函数（ReLU 会砍掉一半负数，方差减半！）
    run_30_layers('有ReLU + Xavier (逐层衰减)', lambda w: nn.init.xavier_normal_(w), use_relu=True)
    run_30_layers('有ReLU + Kaiming (ReLU专用!)', lambda w: nn.init.kaiming_normal_(w, nonlinearity='relu'), use_relu=True)


if __name__ == '__main__':
    demo_gradient_vanishing()
    demo_gradient_exploding()
    demo_breaking_symmetry()
    demo_deep_init_comparison()

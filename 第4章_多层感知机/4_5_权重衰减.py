# 4.5 权重衰减（Weight Decay / L2 正则化）
# 严格复现《动手学深度学习（PyTorch版）》第4章 4.5 节代码（包含 4.5.1 数据、4.5.2 从零实现、4.5.3 简洁实现）

import torch  # 导入 PyTorch 主库
from torch import nn  # 导入神经网络模块
from d2l import torch as d2l  # 导入教材配套工具库 d2l


def generate_high_dim_data(n_train=20, n_test=100, num_inputs=200, batch_size=5, seed=42):
    """4.5.1 生成高维线性回归数据：d=200 维特征，但训练集只有 20 个样本（极易过拟合）"""
    torch.manual_seed(seed)  # 固定随机种子，保证每次实验结果可复现
    # 真实规律 y = 0.05 + sum(0.01 * x_i) + eps，其中 eps ~ N(0, 0.01^2)
    true_w = torch.ones((num_inputs, 1)) * 0.01  # 200 个真实权重全为 0.01，形状 (200, 1)
    true_b = 0.05  # 真实偏置为 0.05

    # 生成训练集（20个样本）和测试集（100个样本）
    train_data = d2l.synthetic_data(true_w, true_b, n_train)
    train_iter = d2l.load_array(train_data, batch_size)
    test_data = d2l.synthetic_data(true_w, true_b, n_test)
    test_iter = d2l.load_array(test_data, batch_size, is_train=False)
    return train_iter, test_iter, true_w, true_b


# ==================== 4.5.2 从零开始实现 ====================
def init_params(num_inputs):
    """初始化线性回归参数 w 和 b"""
    w = torch.normal(0, 1, size=(num_inputs, 1), requires_grad=True)  # 权重从标准正态分布 N(0,1) 采样
    b = torch.zeros(1, requires_grad=True)  # 偏置初始化为 0
    return [w, b]


def l2_penalty(w):
    """定义 L2 范数平方惩罚项：(1/2) * sum(w_i^2)，除以 2 是为了求导时和平方的 2 抵消"""
    return torch.sum(w.pow(2)) / 2


def train_scratch(lambd, train_iter, test_iter, num_inputs, batch_size, ax, seed=0):
    """4.5.2 从零开始实现权重衰减"""
    torch.manual_seed(seed)  # 固定初始化种子，确保 lambd=0 和 lambd=3 从同一个起点出发对比
    w, b = init_params(num_inputs)
    net = lambda X: d2l.linreg(X, w, b)  # 线性模型 y_hat = X @ w + b
    loss = d2l.squared_loss  # 平方损失 0.5 * (y_hat - y)^2
    num_epochs, lr = 100, 0.003

    epochs_rec, train_losses, test_losses = [], [], []
    for epoch in range(num_epochs):
        for X, y in train_iter:
            # 关键一行：把 L2 惩罚项加进原始损失中
            # 广播机制会把标量 lambd * l2_penalty(w) 加到这批 5 个样本各自的损失上
            l = loss(net(X), y) + lambd * l2_penalty(w)
            l.sum().backward()  # 对本批总损失反向传播（惩罚项会被乘 batch_size）
            d2l.sgd([w, b], lr, batch_size)  # sgd 内部除以 batch_size，正好把惩罚项的 batch_size 消掉！
        if (epoch + 1) % 5 == 0:
            epochs_rec.append(epoch + 1)
            # 评估时只看原始预测误差 loss（不加惩罚项），才能公平比较不同 lambd 下的预测好坏
            train_losses.append(d2l.evaluate_loss(net, train_iter, loss))
            test_losses.append(d2l.evaluate_loss(net, test_iter, loss))

    d2l.plot(
        epochs_rec,
        [train_losses, test_losses],
        xlabel='epochs',
        ylabel='loss',
        legend=['train', 'test'],
        xlim=[5, num_epochs],
        yscale='log',
        axes=ax,
    )
    ax.set_title(f'Scratch (lambd={lambd})')
    print(
        f'[从零实现 lambd={lambd}] 最终训练损失: {train_losses[-1]:.6f} | '
        f'最终测试损失: {test_losses[-1]:.6f} | w的L2范数: {torch.norm(w).item():.4f}'
    )


# ==================== 4.5.3 简洁实现 ====================
def train_concise(wd, train_iter, test_iter, num_inputs, ax, seed=0):
    """4.5.3 使用 PyTorch 优化器内置 weight_decay 参数实现权重衰减"""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(num_inputs, 1))
    for param in net.parameters():
        param.data.normal_()  # 原地按标准正态分布 N(0,1) 初始化参数
    loss = nn.MSELoss(reduction='none')  # 均方误差 (y_hat - y)^2，保留每个样本的损失
    num_epochs, lr = 100, 0.003

    # 关键写法：参数分组（列表里放字典），只给权重 weight 施加 weight_decay，偏置 bias 不衰减！
    trainer = torch.optim.SGD(
        [
            {'params': net[0].weight, 'weight_decay': wd},  # 权重组：衰减系数为 wd
            {'params': net[0].bias},                        # 偏置组：不传 weight_decay，默认 0（不衰减）
        ],
        lr=lr,
    )

    epochs_rec, train_losses, test_losses = [], [], []
    for epoch in range(num_epochs):
        for X, y in train_iter:
            trainer.zero_grad()  # ① 清空旧梯度
            l = loss(net(X), y)  # ② 算预测损失（注意：简洁实现不用手动改损失函数，衰减藏在优化器里！）
            l.mean().backward()  # ③ 求均值并反向传播
            trainer.step()       # ④ 优化器内部自动执行权重衰减 + 梯度下降更新
        if (epoch + 1) % 5 == 0:
            epochs_rec.append(epoch + 1)
            train_losses.append(d2l.evaluate_loss(net, train_iter, loss))
            test_losses.append(d2l.evaluate_loss(net, test_iter, loss))

    d2l.plot(
        epochs_rec,
        [train_losses, test_losses],
        xlabel='epochs',
        ylabel='loss',
        legend=['train', 'test'],
        xlim=[5, num_epochs],
        yscale='log',
        axes=ax,
    )
    ax.set_title(f'Concise (weight_decay={wd})')
    print(
        f'[简洁实现 wd={wd}]    最终训练损失: {train_losses[-1]:.6f} | '
        f'最终测试损失: {test_losses[-1]:.6f} | w的L2范数: {net[0].weight.norm().item():.4f}'
    )


if __name__ == '__main__':
    n_train, n_test, num_inputs, batch_size = 20, 100, 200, 5
    train_iter, test_iter, true_w, true_b = generate_high_dim_data(
        n_train=n_train, n_test=n_test, num_inputs=num_inputs, batch_size=batch_size
    )
    print(f'真实权重 true_w 的 L2 范数参考值: {torch.norm(true_w).item():.4f}\n')

    # 创建 2x2 画布：上排是从零实现(0 vs 3)，下排是简洁实现(0 vs 3)
    fig, axes = d2l.plt.subplots(2, 2, figsize=(11, 8))

    # 4.5.2 从零实现对比
    train_scratch(0, train_iter, test_iter, num_inputs, batch_size, ax=axes[0, 0])
    train_scratch(3, train_iter, test_iter, num_inputs, batch_size, ax=axes[0, 1])

    # 4.5.3 简洁实现对比
    train_concise(0, train_iter, test_iter, num_inputs, ax=axes[1, 0])
    train_concise(3, train_iter, test_iter, num_inputs, ax=axes[1, 1])

    fig.tight_layout()
    d2l.plt.show()

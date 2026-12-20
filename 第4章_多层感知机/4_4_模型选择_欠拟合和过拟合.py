# 4.4 模型选择、欠拟合和过拟合（4.4.4 多项式回归实战）
# 严格复现《动手学深度学习（PyTorch版）》第4章 4.4.4 节代码，并把 3 组实验同屏对比

import math  # 导入 math 库，使用 math.gamma(i + 1) 计算阶乘 i!
import numpy as np  # 导入 NumPy 生成多项式特征和噪声
import torch  # 导入 PyTorch 主库
from torch import nn  # 导入神经网络模块
from d2l import torch as d2l  # 导入教材配套工具库 d2l


def generate_polynomial_data(max_degree=20, n_train=100, n_test=100, seed=42):
    """按课本式 (4.4.2) 生成三阶多项式数据：y = 5 + 1.2x - 3.4*(x^2/2!) + 5.6*(x^3/3!) + eps"""
    np.random.seed(seed)  # 固定随机种子，方便每次复现完全一致的曲线和权重
    true_w = np.zeros(max_degree)  # 准备长度为 20 的真实权重数组，默认后 16 个高阶项真实权重都是 0
    true_w[0:4] = np.array([5, 1.2, -3.4, 5.6])  # 只有 0~3 次项有非零真实权重

    # 生成 200 个服从标准正态分布 N(0, 1) 的输入 x，形状 (200, 1)
    features = np.random.normal(size=(n_train + n_test, 1))
    np.random.shuffle(features)  # 随机打乱顺序

    # 利用广播计算 [x^0, x^1, x^2, ..., x^19]，形状 (200, 20)
    poly_features = np.power(features, np.arange(max_degree).reshape(1, -1))
    for i in range(max_degree):
        # 每一列除以 i!（因为 gamma(i + 1) = i!），防止 x^19 数值过大导致梯度爆炸
        poly_features[:, i] /= math.gamma(i + 1)

    # 生成无噪声的真实 y = poly_features @ true_w，形状 (200,)
    labels = np.dot(poly_features, true_w)
    # 加上均值为 0、标准差为 0.1 的正态随机噪声 epsilon ~ N(0, 0.1^2)
    labels += np.random.normal(scale=0.1, size=labels.shape)

    # 统一转成 float32 的 PyTorch 张量
    return [
        torch.tensor(x, dtype=torch.float32)
        for x in [true_w, features, poly_features, labels]
    ]


def evaluate_loss(net, data_iter, loss):  # @save
    """评估给定数据集上模型的平均损失"""                
    net.eval()  # 评估模式
    metric = d2l.Accumulator(2)  # 槽0: 损失总和，槽1: 样本总数
    with torch.no_grad():  # 评估阶段关闭梯度计算
        for X, y in data_iter:
            out = net(X)  # 前向预测，形状 (batch, 1)
            y = y.reshape(out.shape)  # 确保标签形状与预测值一致，防止广播出错
            l = loss(out, y)  # 计算每个样本的平方损失
            metric.add(float(l.sum()), l.numel())  # 累加总损失与样本数
    return metric[0] / metric[1]  # 返回平均损失


def train_poly(
    train_features,
    test_features,
    train_labels,
    test_labels,
    title,
    ax,
    num_epochs=400,
):
    """训练多项式回归模型，并在指定子图 ax 上绘制训练损失与测试损失曲线"""
    torch.manual_seed(42)  # 固定权重初始化种子
    loss = nn.MSELoss(reduction='none')  # 均方误差（不自动求平均，配合 d2l.train_epoch_ch3）
    input_shape = train_features.shape[-1]  # 输入特征数（例如 4 代表用 0~3 次项，2 代表 0~1 次项，20 代表 0~19 次项）

    # 关键细节：bias=False！因为第 0 列特征已经是 x^0 = 1，对应的 w0 就充当了偏置项 b，不需要重复加偏置
    net = nn.Sequential(nn.Linear(input_shape, 1, bias=False))

    batch_size = min(10, train_labels.shape[0])  # 小批量大小为 10
    train_iter = d2l.load_array((train_features, train_labels.reshape(-1, 1)), batch_size)
    test_iter = d2l.load_array((test_features, test_labels.reshape(-1, 1)), batch_size, is_train=False)
    trainer = torch.optim.SGD(net.parameters(), lr=0.01)

    epochs_rec, train_losses, test_losses = [], [], []
    for epoch in range(num_epochs):
        d2l.train_epoch_ch3(net, train_iter, loss, trainer)  # 训练 1 轮
        if epoch == 0 or (epoch + 1) % 20 == 0:  # 第 1 轮和每 20 轮记录一次损失
            epochs_rec.append(epoch + 1)
            train_losses.append(evaluate_loss(net, train_iter, loss))
            test_losses.append(evaluate_loss(net, test_iter, loss))

    # 用对数纵轴 yscale='log' 画出训练损失与测试损失，方便同时看清 1e-2 到 1e2 的数量级变化
    d2l.plot(
        epochs_rec,
        [train_losses, test_losses],
        xlabel='epoch',
        ylabel='loss',
        legend=['train', 'test'],
        xlim=[1, num_epochs],
        ylim=[1e-3, 1e2],
        yscale='log',
        axes=ax,
    )
    ax.set_title(title)

    print(f'=== {title} ===')
    print(f'最终训练损失: {train_losses[-1]:.5f} | 最终测试损失: {test_losses[-1]:.5f}')
    print('学到的权重 weight:', np.round(net[0].weight.data.numpy()[0], 4))
    print()


if __name__ == '__main__':
    max_degree = 20
    n_train, n_test = 100, 100
    true_w, features, poly_features, labels = generate_polynomial_data(
        max_degree=max_degree, n_train=n_train, n_test=n_test
    )
    print('真实权重 true_w (前4项有效，后16项全为0):', true_w[:6].numpy(), '...\n')

    # 创建 1 行 3 列画布，把 正常 / 欠拟合 / 过拟合 同屏对比
    fig, axes = d2l.plt.subplots(1, 3, figsize=(13, 4))

    # 实验 1：三阶多项式拟合（正常：选前 4 维 [1, x, x^2/2!, x^3/3!]，刚好匹配真实规律）
    train_poly(
        poly_features[:n_train, :4],
        poly_features[n_train:, :4],
        labels[:n_train],
        labels[n_train:],
        title='Normal (degree=3, 4 features)',
        ax=axes[0],
        num_epochs=400,
    )

    # 实验 2：线性函数拟合（欠拟合：只给前 2 维 [1, x]，硬用直线拟合三次曲线）
    train_poly(
        poly_features[:n_train, :2],
        poly_features[n_train:, :2],
        labels[:n_train],
        labels[n_train:],
        title='Underfitting (degree=1, 2 features)',
        ax=axes[1],
        num_epochs=400,
    )

    # 实验 3：高阶多项式拟合（过拟合：给满 20 维 [1..x^19/19!]，样本少而特征多，开始拟合噪声）
    train_poly(
        poly_features[:n_train, :],
        poly_features[n_train:, :],
        labels[:n_train],
        labels[n_train:],
        title='Overfitting (degree=19, 20 features)',
        ax=axes[2],
        num_epochs=1500,
    )

    fig.tight_layout()
    d2l.plt.show()

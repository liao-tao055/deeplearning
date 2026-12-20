# 4.6 暂退法（Dropout）—— 纯 PyTorch 核心逻辑版
# 不依赖 d2l、不画图，只保留最核心的：数据加载、手写 dropout_layer、自定义 nn.Module、nn.Dropout 简洁版、原生训练/测试循环

import os
import torch
from torch import nn
from torch.utils import data
import torchvision
from torchvision import transforms


# ==================== 1. 加载数据 ====================
def load_fashion_mnist(batch_size):
    """加载 Fashion-MNIST 数据集（复用第 3 章已下载好的 data 目录）"""
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '第3章_线性神经网络', 'data')
    trans = transforms.ToTensor()
    train_set = torchvision.datasets.FashionMNIST(root=root, train=True, transform=trans, download=True)
    test_set = torchvision.datasets.FashionMNIST(root=root, train=False, transform=trans, download=True)
    train_iter = data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_iter = data.DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_iter, test_iter


# ==================== 2. 核心实现一：手写 Dropout + 自定义 nn.Module（4.6.4） ====================
def dropout_layer(X, dropout):
    """以概率 dropout 随机丢弃元素，并对剩余元素除以 (1 - dropout) 保持期望不变"""
    assert 0 <= dropout <= 1
    if dropout == 1:
        return torch.zeros_like(X)
    if dropout == 0:
        return X
    mask = (torch.rand(X.shape, device=X.device) > dropout).float()
    return mask * X / (1.0 - dropout)


class DropoutNet(nn.Module):
    """自定义双隐藏层 MLP（继承父类 nn.Module）"""

    def __init__(self, num_inputs, num_outputs, num_hiddens1, num_hiddens2,
                 dropout1=0.2, dropout2=0.5):
        super().__init__()  # 必须先调用父类 nn.Module 初始化
        self.num_inputs = num_inputs
        self.dropout1 = dropout1
        self.dropout2 = dropout2
        self.lin1 = nn.Linear(num_inputs, num_hiddens1)
        self.lin2 = nn.Linear(num_hiddens1, num_hiddens2)
        self.lin3 = nn.Linear(num_hiddens2, num_outputs)
        self.relu = nn.ReLU()

    def forward(self, X):
        H1 = self.relu(self.lin1(X.reshape((-1, self.num_inputs))))
        if self.training:  # net.train() 时为 True，net.eval() 时自动为 False
            H1 = dropout_layer(H1, self.dropout1)
        H2 = self.relu(self.lin2(H1))
        if self.training:
            H2 = dropout_layer(H2, self.dropout2)
        return self.lin3(H2)


# ==================== 3. 核心实现二：nn.Sequential + nn.Dropout 简洁版（4.6.5） ====================
def build_concise_net(dropout1=0.2, dropout2=0.5):
    """用 PyTorch 内置 nn.Dropout 搭建完全等价的双隐藏层 MLP"""
    net = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Dropout(dropout1),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Dropout(dropout2),
        nn.Linear(256, 10),
    )

    def init_weights(m):
        if type(m) == nn.Linear:
            nn.init.normal_(m.weight, std=0.01)

    net.apply(init_weights)
    return net


# ==================== 4. 纯原生 PyTorch 训练与评估循环 ====================
def evaluate_accuracy(net, test_iter):
    """计算测试集准确率（关键：必须切 eval() 关闭 Dropout，并关闭梯度计算）"""
    net.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X, y in test_iter:
            preds = net(X).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.numel()
    return correct / total


def train(net, train_iter, test_iter, num_epochs=10, lr=0.5):
    """标准 PyTorch 训练流程：前向 -> 算损失 -> 清梯度 -> 反向传播 -> 更新参数"""
    loss_fn = nn.CrossEntropyLoss()  # 默认 reduction='mean'，直接返回本批平均损失标量
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)

    for epoch in range(num_epochs):
        net.train()  # 开启训练模式（激活 Dropout）
        total_loss, train_correct, train_total = 0.0, 0, 0

        for X, y in train_iter:
            y_hat = net(X)
            l = loss_fn(y_hat, y)

            optimizer.zero_grad()  # ① 清零旧梯度
            l.backward()           # ② 反向传播算梯度
            optimizer.step()       # ③ 更新参数

            total_loss += l.item() * y.numel()
            train_correct += (y_hat.argmax(dim=1) == y).sum().item()
            train_total += y.numel()

        train_loss = total_loss / train_total
        train_acc = train_correct / train_total
        test_acc = evaluate_accuracy(net, test_iter)
        print(
            f'第 {epoch + 1:2d} 轮 | 训练损失: {train_loss:.4f} | '
            f'训练准确率: {train_acc:.4f} | 测试准确率: {test_acc:.4f}'
        )


if __name__ == '__main__':
    train_iter, test_iter = load_fashion_mnist(batch_size=256)

    print('=== 方式一：手写 dropout_layer + 自定义 DropoutNet (4.6.4) ===')
    torch.manual_seed(42)
    net_scratch = DropoutNet(784, 10, 256, 256, dropout1=0.2, dropout2=0.5)
    train(net_scratch, train_iter, test_iter, num_epochs=10, lr=0.5)

    print('\n=== 方式二：nn.Sequential + nn.Dropout 简洁版 (4.6.5) ===')
    torch.manual_seed(42)
    net_concise = build_concise_net(dropout1=0.2, dropout2=0.5)
    train(net_concise, train_iter, test_iter, num_epochs=10, lr=0.5)

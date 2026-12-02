# 3.3 线性回归的简洁实现
# 严格复现《动手学深度学习（PyTorch版）》第3章 3.3 节代码

import numpy as np
import torch
from torch import nn
from torch.utils import data
from d2l import torch as d2l


def load_array(data_arrays, batch_size, is_train=True):  # @save
    """构造一个PyTorch数据迭代器"""
    dataset = data.TensorDataset(*data_arrays)
    return data.DataLoader(dataset, batch_size, shuffle=is_train)


if __name__ == '__main__':
    # 3.3.1 生成数据集
    true_w = torch.tensor([2, -3.4])
    true_b = 4.2
    features, labels = d2l.synthetic_data(true_w, true_b, 1000)

    # 3.3.2 读取数据集
    batch_size = 10
    data_iter = load_array((features, labels), batch_size)
    print(next(iter(data_iter)))

    # 3.3.3 定义模型
    net = nn.Sequential(nn.Linear(2, 1))

    # 3.3.4 初始化模型参数
    net[0].weight.data.normal_(0, 0.01)
    net[0].bias.data.fill_(0)

    # 3.3.5 定义损失函数
    loss = nn.MSELoss()

    # 3.3.6 定义优化算法
    trainer = torch.optim.SGD(net.parameters(), lr=0.03)

    # 3.3.7 训练
    num_epochs = 3
    for epoch in range(num_epochs):
        for X, y in data_iter:
            l = loss(net(X), y)
            trainer.zero_grad()
            l.backward()
            trainer.step()
        l = loss(net(features), labels)
        print(f'epoch {epoch + 1}, loss {l:f}')

    w = net[0].weight.data
    print('w的估计误差：', true_w - w.reshape(true_w.shape))
    b = net[0].bias.data
    print('b的估计误差：', true_b - b)

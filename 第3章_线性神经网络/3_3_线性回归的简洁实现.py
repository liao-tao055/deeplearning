# 3.3 线性回归的简洁实现
# 严格复现《动手学深度学习（PyTorch版）》第3章 3.3 节代码

import numpy as np  # 导入 NumPy 科学计算库
import torch  # 导入 PyTorch 主库
from torch import nn  # 导入 PyTorch 神经网络模块 nn（里面有现成的线性层、损失函数等）
from torch.utils import data  # 导入 PyTorch 数据加载工具模块（用于打包和批量读取数据）
from d2l import torch as d2l  # 导入教材配套工具库 d2l


def load_array(data_arrays, batch_size, is_train=True):  # @save  # 定义数据加载器函数（替代 3.2 手写的 data_iter）
    """构造一个PyTorch数据迭代器"""
    dataset = data.TensorDataset(*data_arrays)  # 把 (特征, 标签) 打包成 PyTorch 数据集对象（*号表示把元组拆开传入）
    return data.DataLoader(dataset, batch_size, shuffle=is_train)  # 返回内置批量读取器；训练时 shuffle=True 表示每轮自动打乱


if __name__ == '__main__':  # 只有直接运行本文件时才执行下面代码
    # 3.3.1 生成数据集
    true_w = torch.tensor([2, -3.4])  # 设定真实权重 w = [2, -3.4]
    true_b = 4.2  # 设定真实偏置 b = 4.2
    features, labels = d2l.synthetic_data(true_w, true_b, 1000)  # 直接调用 d2l 现成函数生成 1000 条模拟数据

    # 3.3.2 读取数据集
    batch_size = 10  # 设置每个小批量读取 10 个样本
    data_iter = load_array((features, labels), batch_size)  # 调用上面的函数生成数据迭代器
    print(next(iter(data_iter)))  # 用 iter() 和 next() 取出第 1 批数据并打印，检查数据格式是否正确

    # 3.3.3 定义模型
    net = nn.Sequential(nn.Linear(2, 1))  # 用 Sequential 容器搭一个单层网络：nn.Linear(2, 1) 表示输入2个特征、输出1个预测值

    # 3.3.4 初始化模型参数
    net[0].weight.data.normal_(0, 0.01)  # 取出第0层（Linear层）的权重，用均值0、标准差0.01的正态分布原地替换初始化（末尾_表示原地修改）
    net[0].bias.data.fill_(0)  # 取出第0层的偏置，全部原地填充初始化为 0

    # 3.3.5 定义损失函数
    loss = nn.MSELoss()  # 直接使用 PyTorch 内置的均方误差损失函数（默认就已经对批量求了平均）

    # 3.3.6 定义优化算法
    trainer = torch.optim.SGD(net.parameters(), lr=0.03)  # 创建官方的 SGD 优化器，把模型所有参数交给它管理，学习率设为 0.03

    # 3.3.7 训练
    num_epochs = 3  # 设置训练 3 个轮次
    for epoch in range(num_epochs):  # 外层循环：遍历每一轮
        for X, y in data_iter:  # 内层循环：自动按批取出特征 X 和标签 y
            l = loss(net(X), y)  # 前向传播：把 X 喂进模型 net(X) 得到预测值，再算损失 l
            trainer.zero_grad()  # 先把优化器里所有参数的旧梯度清零
            l.backward()  # 反向传播：自动计算损失关于所有参数的梯度
            trainer.step()  # 优化器自动按梯度和学习率更新一步参数（不用再手写 param -= ...）
        l = loss(net(features), labels)  # 每轮结束后，计算整个数据集上的损失
        print(f'epoch {epoch + 1}, loss {l:f}')  # 打印当前轮次和总损失

    w = net[0].weight.data  # 从网络第 0 层取出训练好的权重 w
    print('w的估计误差：', true_w - w.reshape(true_w.shape))  # 打印真实 w 与学到的 w 之间的误差
    b = net[0].bias.data  # 从网络第 0 层取出训练好的偏置 b
    print('b的估计误差：', true_b - b)  # 打印真实 b 与学到的 b 之间的误差

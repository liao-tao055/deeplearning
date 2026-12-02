# 3.2 线性回归的从零开始实现
# 严格复现《动手学深度学习（PyTorch版）》第3章 3.2 节代码

import random  # 导入随机数库，后面用来把样本顺序打乱（洗牌）
import torch  # 导入 PyTorch，用来创建张量、自动求导和做矩阵计算
from d2l import torch as d2l  # 导入教材配套工具库 d2l


def synthetic_data(w, b, num_examples):  # @save  # 定义“人造数据集”函数：根据真实权重w、偏置b和样本数生成数据
    """生成y=Xw+b+噪声"""
    X = torch.normal(0, 1, (num_examples, len(w)))  # 生成特征矩阵X：均值为0、标准差为1的正态分布随机数，形状为(样本数, 特征数)
    y = torch.matmul(X, w) + b  # 按真实线性公式 y = Xw + b 计算没有噪声的理想标签（matmul是矩阵乘法）
    y += torch.normal(0, 0.01, y.shape)  # 给 y 加上微小的随机高斯噪声（均值0、标准差0.01），模拟真实测量误差
    return X, y.reshape((-1, 1))  # 返回特征 X，以及把标签 y 变形为列向量（-1表示行数自动推算，1表示1列）


def data_iter(batch_size, features, labels):  # 定义小批量数据读取器，每次吐出 batch_size 个随机样本
    num_examples = len(features)  # 获取数据集总共有多少个样本
    indices = list(range(num_examples))  # 生成样本编号列表 [0, 1, 2, ..., num_examples-1]
    # 这些样本是随机读取的，没有特定的顺序
    random.shuffle(indices)  # 原地打乱编号列表，保证每次取数据的顺序是随机的
    for i in range(0, num_examples, batch_size):  # 从 0 开始，每次跨步 batch_size 遍历所有样本
        batch_indices = torch.tensor(  # 把这一批切片出来的编号转成 PyTorch 张量，方便用来索引特征和标签
            indices[i: min(i + batch_size, num_examples)]  # 取出从 i 开始的这一批编号；用 min 防止最后一批不够时越界
        )
        yield features[batch_indices], labels[batch_indices]  # yield 让函数变成生成器：每次循环暂停并交出一小批 (X, y)


def linreg(X, w, b):  # @save  # 定义线性回归模型的前向计算函数
    """线性回归模型"""
    return torch.matmul(X, w) + b  # 矩阵乘法 Xw 再加上偏置 b（通过广播机制加到每个样本上），得到预测值


def squared_loss(y_hat, y):  # @save  # 定义均方损失函数，用来衡量预测值 y_hat 和真实值 y 差多少
    """均方损失"""
    return (y_hat - y.reshape(y_hat.shape)) ** 2 / 2  # 先确保 y 和 y_hat 形状一致再相减、平方、除以2（求导系数正好消掉）


def sgd(params, lr, batch_size):  # @save  # 定义小批量随机梯度下降（SGD）优化算法，用来更新参数
    """小批量随机梯度下降"""
    with torch.no_grad():  # 临时关闭自动求导跟踪（更新参数本身只是改数值，不需要算进计算图里求梯度）
        for param in params:  # 依次遍历需要更新的参数（比如 w 和 b）
            param -= lr * param.grad / batch_size  # 沿负梯度方向走一步：新参数 = 旧参数 - 学习率 * 平均梯度（/batch_size求均值）
            param.grad.zero_()  # 手动把梯度清零！否则下一次 backward() 计算的梯度会累加到这一次上面


if __name__ == '__main__':  # 只有直接运行本文件时才执行下面代码
    # 3.2.1 生成数据集
    true_w = torch.tensor([2, -3.4])  # 设定隐藏的“上帝视角”真实权重 w = [2, -3.4]（模型训练的目标就是猜出它）
    true_b = 4.2  # 设定隐藏的“上帝视角”真实偏置 b = 4.2
    features, labels = synthetic_data(true_w, true_b, 1000)  # 调用函数生成 1000 条模拟训练数据

    print('features:', features[0], '\nlabel:', labels[0])  # 打印第 0 号样本的特征（2个数）和对应标签（1个数）看看长啥样

    # 3.2.2 读取数据集
    batch_size = 10  # 设置每个小批量包含 10 个样本
    for X, y in data_iter(batch_size, features, labels):  # 从数据迭代器中取出一批数据
        print(X, '\n', y)  # 打印这第 1 批的 10 个样本特征和标签
        break  # 打印完第一批就立刻跳出循环（只是为了展示效果）

    # 3.2.3 初始化模型参数
    w = torch.normal(0, 0.01, size=(2, 1), requires_grad=True)  # 随机初始化权重 w（形状 2x1），requires_grad=True 表示需要追踪梯度
    b = torch.zeros(1, requires_grad=True)  # 把偏置 b 初始化为 0（形状 1），同样开启梯度追踪

    # 3.2.7 训练
    lr = 0.03  # 设置学习率（每次更新参数迈出的步子大小）
    num_epochs = 3  # 设置训练轮数（把整个数据集完整扫 3 遍）
    net = linreg  # 指定使用的模型函数是前面写的 linreg
    loss = squared_loss  # 指定使用的损失函数是前面写的 squared_loss

    for epoch in range(num_epochs):  # 外层循环：控制总共训练多少轮（epoch）
        for X, y in data_iter(batch_size, features, labels):  # 内层循环：每一轮把所有样本按每批 10 个依次取出来训练
            l = loss(net(X, w, b), y)  # X和y的小批量损失（把这批 X 喂给模型预测，再算预测值与真实 y 的误差）
            # 因为l形状是(batch_size,1)，而不是一个标量。l中的所有元素被加到一起，
            # 并以此计算关于[w,b]的梯度
            l.sum().backward()  # 先把这批 10 个样本的损失求和变成一个数，再调用 backward() 自动算出 w 和 b 的梯度
            sgd([w, b], lr, batch_size)  # 使用参数的梯度更新参数（走一小步并清零梯度）
        with torch.no_grad():  # 每跑完一轮，在关闭求导的情况下评估一下整体训练效果
            train_l = loss(net(features, w, b), labels)  # 用当前学到的 w 和 b 计算全部 1000 个训练样本的损失
            print(f'epoch {epoch + 1}, loss {float(train_l.mean()):f}')  # 打印当前轮次和全集平均损失（正常应该越来越小）

    print(f'w的估计误差: {true_w - w.reshape(true_w.shape)}')  # 对比真实 w 和学到的 w 差多少（越接近 0 说明学得越准）
    print(f'b的估计误差: {true_b - b}')  # 对比真实 b 和学到的 b 差多少（越接近 0 说明学得越准）

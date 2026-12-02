# 3.7 softmax回归的简洁实现
# 严格复现《动手学深度学习（PyTorch版）》第3章 3.7 节代码

from importlib.util import module_from_spec, spec_from_file_location  # 导入按文件路径动态加载 Python 模块的工具
from pathlib import Path  # 导入路径处理工具 Path
import torch  # 导入 PyTorch 主库
from torch import nn  # 导入 PyTorch 神经网络模块 nn
from d2l import torch as d2l  # 导入教材配套工具库 d2l


def _load_ch3_dataset_fn():  # 定义辅助函数：导入 3_5_图像分类数据集.py 里的加载数据集函数
    spec = spec_from_file_location(  # 根据文件绝对路径生成模块加载配置
        'ch3_dataset', Path(__file__).with_name('3_5_图像分类数据集.py')  # 定位到同目录下的 3_5_图像分类数据集.py
    )
    mod = module_from_spec(spec)  # 创建一个空模块对象
    spec.loader.exec_module(mod)  # 执行该文件代码，加载模块内容
    return mod.load_data_fashion_mnist  # 返回加载 Fashion-MNIST 数据集的函数


def init_weights(m):  # 定义参数初始化回调函数（配合 net.apply 使用，m 代表网络里的每一层）
    if type(m) == nn.Linear:  # 如果当前这一层是线性全连接层（nn.Linear）
        nn.init.normal_(m.weight, std=0.01)  # 就把这一层的权重按“均值0、标准差0.01的正态分布”原地随机初始化


if __name__ == '__main__':  # 只有直接运行本文件时才执行下面代码
    load_data_fashion_mnist = _load_ch3_dataset_fn()  # 获取数据集加载函数
    batch_size = 256  # 设置批量大小为 256
    train_iter, test_iter = load_data_fashion_mnist(batch_size)  # 加载训练集和测试集数据迭代器

    # 3.7.1 初始化模型参数
    # PyTorch不会隐式地调整输入的形状。因此，
    # 我们在线性层前定义了展平层（flatten），来调整网络输入的形状
    net = nn.Sequential(nn.Flatten(), nn.Linear(784, 10))  # 搭积木：第1层把(256,1,28,28)展平成(256,784)，第2层线性映射到10个输出分数
    net.apply(init_weights)  # 对网络里的每一层自动调用一次 init_weights，把 Linear 层的权重初始化好

    # 3.7.2 重新审视Softmax的实现
    loss = nn.CrossEntropyLoss(reduction='none')  # 官方交叉熵损失（内部已自带稳定的softmax，不需手动写softmax；reduction='none'保留每个样本的损失）

    # 3.7.3 优化算法
    trainer = torch.optim.SGD(net.parameters(), lr=0.1)  # 使用 PyTorch 官方的 SGD 优化器，管理模型参数，学习率设为 0.1

    # 3.7.4 训练
    num_epochs = 10  # 设置训练 10 个轮次
    d2l.train_ch3(net, train_iter, test_iter, loss, num_epochs, trainer)  # 直接调用 d2l 封装好的第3章通用训练函数完成训练
    d2l.plt.show()  # 弹出窗口显示训练过程曲线图

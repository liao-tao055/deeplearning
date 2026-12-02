# 3.7 softmax回归的简洁实现
# 严格复现《动手学深度学习（PyTorch版）》第3章 3.7 节代码

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import torch
from torch import nn
from d2l import torch as d2l


def _load_ch3_dataset_fn():
    spec = spec_from_file_location(
        'ch3_dataset', Path(__file__).with_name('3_5_图像分类数据集.py')
    )
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_data_fashion_mnist


def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.normal_(m.weight, std=0.01)


if __name__ == '__main__':
    load_data_fashion_mnist = _load_ch3_dataset_fn()
    batch_size = 256
    train_iter, test_iter = load_data_fashion_mnist(batch_size)

    # 3.7.1 初始化模型参数
    # PyTorch不会隐式地调整输入的形状。因此，
    # 我们在线性层前定义了展平层（flatten），来调整网络输入的形状
    net = nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
    net.apply(init_weights)

    # 3.7.2 重新审视Softmax的实现
    loss = nn.CrossEntropyLoss(reduction='none')

    # 3.7.3 优化算法
    trainer = torch.optim.SGD(net.parameters(), lr=0.1)

    # 3.7.4 训练
    num_epochs = 10
    d2l.train_ch3(net, train_iter, test_iter, loss, num_epochs, trainer)
    d2l.plt.show()

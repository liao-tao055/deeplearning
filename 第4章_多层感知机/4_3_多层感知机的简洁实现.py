# 4.3 多层感知机的简洁实现
# 严格复现《动手学深度学习（PyTorch版）》第4章 4.3 节代码

from importlib.util import module_from_spec, spec_from_file_location  # 导入按文件路径动态加载模块的工具
from pathlib import Path  # 导入路径处理工具 Path
import torch  # 导入 PyTorch 主库
from torch import nn  # 导入 PyTorch 神经网络模块（包含层、激活函数、损失函数、初始化等）
from d2l import torch as d2l  # 导入教材配套工具库 d2l


def _load_ch3_dataset_fn():  # 复用第3章 3.5 节已经下载好的 Fashion-MNIST 数据集加载函数，避免重复下载
    ch3_dataset_path = (
        Path(__file__).resolve().parent.parent / '第3章_线性神经网络' / '3_5_图像分类数据集.py'
    )
    spec = spec_from_file_location('ch3_dataset', ch3_dataset_path)  # 创建模块加载配置
    mod = module_from_spec(spec)  # 创建空模块对象
    spec.loader.exec_module(mod)  # 执行文件代码，加载里面的函数
    return mod.load_data_fashion_mnist  # 返回 load_data_fashion_mnist 函数


def init_weights(m):  # 定义参数初始化回调函数（配合 net.apply 使用，m 代表网络里的每一个子模块）
    if type(m) == nn.Linear:  # 只对“全连接线性层”初始化（跳过 Flatten 和 ReLU，因为它们没有权重参数）
        nn.init.normal_(m.weight, std=0.01)  # 把当前线性层的 weight 原地初始化为：均值0、标准差0.01的正态分布
        # 注：m.bias 默认已经由 nn.Linear 初始化好了（也可以按需用 nn.init.zeros_(m.bias) 显式清零）


def inspect_forward_shapes(net, X):  # 教学辅助函数：逐层打印一批数据流过网络时的形状变化，帮你彻底看懂每一层干了什么
    print('=== 单批数据流过每一层时的形状变化 ===')
    print(f'原始输入 X 形状: {tuple(X.shape)}  (batch_size, 通道数, 高, 宽)')
    out = X
    for idx, layer in enumerate(net):  # 按顺序遍历 nn.Sequential 里的每一个子层
        out = layer(out)  # 让数据穿过当前这一层
        print(f'经过第 {idx} 层 {layer!r:35s} -> 输出形状: {tuple(out.shape)}')
    print()


if __name__ == '__main__':  # 只有直接运行本文件时才执行下面代码（Windows多进程 DataLoader 也必须放在 __main__ 下）
    # 4.3.1 模型：按流水线顺序拼接 4 个模块
    net = nn.Sequential(
        nn.Flatten(),          # 第0层：保留第0维(batch_size)，把后面的 (1, 28, 28) 展平为 784
        nn.Linear(784, 256),   # 第1层（隐藏层线性部分）：输入 784 维 -> 输出 256 维，内部自带 weight(256,784) 和 bias(256,)
        nn.ReLU(),             # 第2层（隐藏层激活函数）：按元素执行 max(0, x)，不改变张量形状，也没有可学习参数
        nn.Linear(256, 10),    # 第3层（输出层）：输入 256 维 -> 输出 10 个类别的未归一化打分（logits）
    )

    # 对 net 及其所有子层递归调用 init_weights，把两个 nn.Linear 的权重初始化为 N(0, 0.01^2)
    net.apply(init_weights)

    # 设置超参数：小批量大小=256，学习率=0.1，训练轮数=10
    batch_size, lr, num_epochs = 256, 0.1, 10

    # 定义交叉熵损失函数：
    # 1) 内部自带数值稳定的 log_softmax + NLLLoss，所以模型最后一层直接输出 logits，不要手动套 softmax
    # 2) reduction='none' 表示不自动求平均/求和，而是返回每个样本各自的损失（形状 (batch_size,)），配合 d2l.train_ch3 使用
    loss = nn.CrossEntropyLoss(reduction='none')

    # 定义小批量随机梯度下降优化器：
    # net.parameters() 会自动收集两个 nn.Linear 的所有可训练参数（W1, b1, W2, b2），交由 SGD 统一更新
    trainer = torch.optim.SGD(net.parameters(), lr=lr)

    # 读取 Fashion-MNIST 训练集（60000 张）和测试集（10000 张）迭代器
    load_data_fashion_mnist = _load_ch3_dataset_fn()
    train_iter, test_iter = load_data_fashion_mnist(batch_size)

    # 先取出第一批样本，直观打印数据穿过每一层后的形状变化
    sample_X, sample_y = next(iter(train_iter))
    inspect_forward_shapes(net, sample_X)

    # 打印模型中所有可学习参数的名称与形状，直观看到 net.parameters() 里到底装了什么
    print('=== net.named_parameters() 中包含的全部可训练参数 ===')
    for name, param in net.named_parameters():
        print(f'参数名: {name:12s} | 形状: {str(tuple(param.shape)):12s} | 元素个数: {param.numel()}')
    print()

    # 开始训练 10 个 epoch（内部会自动做：前向传播 -> 算损失 -> 清梯度 -> 反向传播 -> 更新参数 -> 评估精度 -> 实时画图）
    d2l.train_ch3(net, train_iter, test_iter, loss, num_epochs, trainer)
    d2l.plt.show()  # 弹出窗口显示训练损失、训练精度、测试精度三条曲线

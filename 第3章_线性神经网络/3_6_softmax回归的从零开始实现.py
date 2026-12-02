# 3.6 softmax回归的从零开始实现
# 严格复现《动手学深度学习（PyTorch版）》第3章 3.6 节代码

from importlib.util import module_from_spec, spec_from_file_location  # 导入按文件路径动态加载 Python 模块的工具（因为文件名以数字开头不能直接 import）
from pathlib import Path  # 导入面向对象路径处理工具 Path
import torch  # 导入 PyTorch 主库
from IPython import display  # 导入 IPython 的显示刷新工具（用于在 Notebook 中动态刷新画图动画）
from d2l import torch as d2l  # 导入教材配套工具库 d2l


def _load_ch3_dataset_fn():  # 定义辅助函数：从同目录下的 3_5_图像分类数据集.py 导入数据集加载函数
    spec = spec_from_file_location(  # 根据文件绝对路径创建模块加载说明书
        'ch3_dataset', Path(__file__).with_name('3_5_图像分类数据集.py')  # 找到当前文件同级目录下的 3_5_图像分类数据集.py
    )
    mod = module_from_spec(spec)  # 根据说明书创建一个空模块对象
    spec.loader.exec_module(mod)  # 执行该文件代码，把里面的函数加载进模块对象 mod 里
    return mod.load_data_fashion_mnist  # 返回 3.5 节写好的 load_data_fashion_mnist 函数


def softmax(X):  # 定义 softmax 运算：把任意实数分数变成“总和为1的正概率”
    X_exp = torch.exp(X)  # 第一步：对矩阵 X 的每个元素做指数运算 e^x，确保所有数变成正数
    partition = X_exp.sum(1, keepdim=True)  # 第二步：按行（axis=1）求和算出每行总分，keepdim=True 保持二维形状以便广播相除
    return X_exp / partition  # 这里应用了广播机制（每个元素除以所在行的总和，得到每一类的概率）


def net(X):  # 定义从零开始的 softmax 回归模型
    return softmax(torch.matmul(X.reshape((-1, W.shape[0])), W) + b)  # 先把每张(1,28,28)图片展平为长度为784的向量，算 XW+b，再经 softmax 转概率


def cross_entropy(y_hat, y):  # 定义交叉熵损失函数（y_hat 是预测概率矩阵，y 是真实类别编号）
    return -torch.log(y_hat[range(len(y_hat)), y])  # 挑出每个样本对应“真实类别”的预测概率，取负对数 -log(p)；猜得越准损失越接近0


def accuracy(y_hat, y):  # @save  # 定义计算预测准确个数（注意是“个数”不是比例）的函数
    """计算预测正确的数量"""
    if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:  # 如果 y_hat 是二维且有多列（每列代表一个类别的概率）
        y_hat = y_hat.argmax(axis=1)  # 找出每行概率最大的那个列下标，作为模型最终预测的类别编号
    cmp = y_hat.type(y.dtype) == y  # 把预测类别转成和真实标签 y 一样的数据类型，逐个比较是否相等（得到 True/False 张量）
    return float(cmp.type(y.dtype).sum())  # 把 True 当 1、False 当 0 求和，转成 Python 浮点数返回猜对的样本个数


class Accumulator:  # @save  # 定义一个万能累加器类，用来统计多个指标的总和（如总损失、猜对总数、样本总数）
    """在n个变量上累加"""

    def __init__(self, n):  # 构造函数，传入要同时统计几个变量 n
        self.data = [0.0] * n  # 初始化一个长度为 n、全为 0.0 的列表

    def add(self, *args):  # 传入任意多个数值，分别加到对应的槽位上
        self.data = [a + float(b) for a, b in zip(self.data, args)]  # 把旧值 a 和新传入的值 b 一一配对相加

    def reset(self):  # 清零方法
        self.data = [0.0] * len(self.data)  # 把所有槽位重新重置为 0.0

    def __getitem__(self, idx):  # 魔法方法：让我们可以像列表一样用 metric[0] 读取第 idx 个累计值
        return self.data[idx]  # 返回第 idx 个累计结果


def evaluate_accuracy(net, data_iter):  # @save  # 定义模型评估函数：计算模型在某个数据集（通常是测试集）上的总正确率
    """计算在指定数据集上模型的精度"""
    if isinstance(net, torch.nn.Module):  # 如果传进来的模型是 PyTorch 的 nn.Module 对象（比如 3.7 节的模型）
        net.eval()  # 将模型设置为评估模式（关闭训练特有的行为，如 Dropout 等）
    metric = Accumulator(2)  # 正确预测数、预测总数（创建一个存 2 个数字的累加器）
    with torch.no_grad():  # 评估阶段只需要算预测结果，不需要更新参数，所以关闭梯度计算省内存提速度
        for X, y in data_iter:  # 一批一批遍历数据集
            metric.add(accuracy(net(X), y), y.numel())  # 第0槽累加本批猜对的数量，第1槽累加本批样本数（y.numel()）
    return metric[0] / metric[1]  # 返回“总猜对数 / 总样本数”，即整体分类精度（0~1 之间）


def train_epoch_ch3(net, train_iter, loss, updater):  # @save  # 定义训练“一个轮次（epoch）”的函数
    """训练模型一个迭代周期（定义见第3章）"""
    # 将模型设置为训练模式
    if isinstance(net, torch.nn.Module):  # 如果是 PyTorch 内置模型对象
        net.train()  # 切换到训练模式
    # 训练损失总和、训练准确度总和、样本数
    metric = Accumulator(3)  # 创建一个 3 槽位累加器，分别累计：(1)损失总和 (2)猜对总个数 (3)样本总个数
    for X, y in train_iter:  # 逐批遍历训练集
        # 计算梯度并更新参数
        y_hat = net(X)  # 前向传播：把图片 X 输入模型算出预测结果 y_hat
        l = loss(y_hat, y)  # 计算这批样本的交叉熵损失 l
        if isinstance(updater, torch.optim.Optimizer):  # 判断优化器是不是 PyTorch 官方内置的（如 torch.optim.SGD）
            # 使用PyTorch内置的优化器和损失函数
            updater.zero_grad()  # 清空上一批残留的梯度
            l.mean().backward()  # 对这批损失求均值后反向传播算梯度
            updater.step()  # 更新一步模型参数
        else:  # 否则，说明是我们自己手写的更新函数（如本节的 updater）
            # 使用定制的优化器和损失函数
            l.sum().backward()  # 对这批损失求和后反向传播算梯度（梯度里包含了 batch_size 的倍数）
            updater(X.shape[0])  # 调用手写更新函数，并传入当前批量大小（用来除以 batch_size 求平均梯度）
        metric.add(float(l.sum()), accuracy(y_hat, y), y.numel())  # 把本批的总损失、猜对数、样本数累加记录下来
    # 返回训练损失和训练精度
    return metric[0] / metric[2], metric[1] / metric[2]  # 返回本轮的：(平均训练损失, 平均训练精度)


class Animator:  # @save  # 定义动态绘图类，用来在训练时实时记录并画出损失和精度曲线
    """在动画中绘制数据"""

    def __init__(  # 构造函数，接收横纵轴标签、范围、图例名称、线型颜色、图片尺寸等配置
        self, xlabel=None, ylabel=None, legend=None, xlim=None,
        ylim=None, xscale='linear', yscale='linear',
        fmts=('-', 'm--', 'g-.', 'r:'), nrows=1, ncols=1,
        figsize=(3.5, 2.5),
    ):
        # 增量地绘制多条线
        if legend is None:  # 如果没传图例列表
            legend = []  # 默认设为空列表，避免报错
        d2l.use_svg_display()  # 启用 svg 显示格式
        self.fig, self.axes = d2l.plt.subplots(nrows, ncols, figsize=figsize)  # 创建画布 fig 和坐标轴 axes
        if nrows * ncols == 1:  # 如果只有 1 张子图
            self.axes = [self.axes, ]  # 把单个轴对象包成单元素列表，方便后面统一用 self.axes[0] 访问
        # 使用lambda函数捕获参数
        self.config_axes = lambda: d2l.set_axes(  # 定义一个无参小函数，每次重绘后用来重新设置坐标轴标题、范围和图例
            self.axes[0], xlabel, ylabel, xlim, ylim, xscale, yscale, legend
        )
        self.X, self.Y, self.fmts = None, None, fmts  # 初始化存放曲线 X/Y 坐标点列表的变量和线型样式

    def add(self, x, y):  # 往图表里追加新的数据点（比如每跑完一轮就画一个新点）
        # 向图表中添加多个数据点
        if not hasattr(y, "__len__"):  # 如果 y 只是单个数字而不是列表/元组
            y = [y]  # 把它包成单元素列表
        n = len(y)  # 看一共有几条曲线要画（比如 3 条：train loss、train acc、test acc）
        if not hasattr(x, "__len__"):  # 如果 x 只是单个数字（比如第几轮 epoch）
            x = [x] * n  # 复制 n 份，让每条曲线都共用这个横坐标 x
        if not self.X:  # 如果是第一次添加数据，self.X 还是空的
            self.X = [[] for _ in range(n)]  # 为 n 条曲线分别建好 n 个空的 X 坐标列表
        if not self.Y:  # 如果是第一次添加数据，self.Y 还是空的
            self.Y = [[] for _ in range(n)]  # 为 n 条曲线分别建好 n 个空的 Y 坐标列表
        for i, (a, b) in enumerate(zip(x, y)):  # 遍历每条曲线的新坐标 (a, b)
            if a is not None and b is not None:  # 只有横纵坐标都有效时才记录
                self.X[i].append(a)  # 把横坐标 a 追加到第 i 条曲线里
                self.Y[i].append(b)  # 把纵坐标 b 追加到第 i 条曲线里
        self.axes[0].cla()  # 先清空画布上的旧图像（为重画做准备）
        for x, y, fmt in zip(self.X, self.Y, self.fmts):  # 遍历每条曲线目前为止收集到的所有点
            self.axes[0].plot(x, y, fmt)  # 用指定的颜色和线型 fmt 重新画出来
        self.config_axes()  # 重新贴上坐标轴标签、刻度和图例
        display.display(self.fig)  # 在交互式环境（如 Jupyter）中显示更新后的图表
        display.clear_output(wait=True)  # 刷新输出区（在纯终端跑脚本时，最终靠后面的 plt.show() 弹窗显示）


def train_ch3(net, train_iter, test_iter, loss, num_epochs, updater):  # @save  # 定义完整的第 3 章通用训练总流程函数
    """训练模型（定义见第3章）"""
    animator = Animator(  # 创建绘图动画器，准备画 3 条线：训练损失、训练精度、测试精度
        xlabel='epoch', xlim=[1, num_epochs], ylim=[0.3, 0.9],  # 横轴是轮次，纵轴显示 0.3~0.9
        legend=['train loss', 'train acc', 'test acc'],  # 3 条曲线对应的图例名称
    )
    for epoch in range(num_epochs):  # 循环训练 num_epochs 轮
        train_metrics = train_epoch_ch3(net, train_iter, loss, updater)  # 训练 1 轮，拿到 (训练平均损失, 训练平均精度)
        test_acc = evaluate_accuracy(net, test_iter)  # 用测试集考一次试，拿到当前模型在没见过的数据上的精度
        animator.add(epoch + 1, train_metrics + (test_acc,))  # 把这 3 个指标加进图表里画出来
        print(  # 在终端打印这一轮的训练损失、训练精度和测试精度，方便在命令行观察训练过程
            f'epoch {epoch + 1}, train loss {train_metrics[0]:.4f}, '  # 保留 4 位小数
            f'train acc {train_metrics[1]:.4f}, test acc {test_acc:.4f}'  # 保留 4 位小数
        )
    train_loss, train_acc = train_metrics  # 取出最后一轮的训练损失和训练精度做最终健康检查
    assert train_loss < 0.5, train_loss  # 断言检查：如果训练损失没降到 0.5 以下就报错提醒
    assert train_acc <= 1 and train_acc > 0.7, train_acc  # 断言检查：训练精度应正常大于 70% 且不超过 100%
    assert test_acc <= 1 and test_acc > 0.7, test_acc  # 断言检查：测试精度应正常大于 70% 且不超过 100%


def predict_ch3(net, test_iter, n=6):  # @save  # 定义预测展示函数：拿测试集前 n 张图看看猜得对不对
    """预测标签（定义见第3章）"""
    for X, y in test_iter:  # 从测试集中取出第 1 批图片和真实标签
        break  # 只取这一批就跳出循环
    trues = d2l.get_fashion_mnist_labels(y)  # 把真实数字标签转成英文衣物名称
    preds = d2l.get_fashion_mnist_labels(net(X).argmax(axis=1))  # 让模型预测这批图，取最大概率下标再转成英文名称
    titles = [true + '\n' + pred for true, pred in zip(trues, preds)]  # 把每张图的“真实名\n预测名”拼成两行标题
    d2l.show_images(  # 画出前 n 张图进行对比
        X[0:n].reshape((n, 28, 28)), 1, n, titles=titles[0:n]  # 把图片变形为 (n,28,28)，按 1 行 n 列画出来
    )


if __name__ == '__main__':  # 只有直接运行本文件时才执行下面代码
    load_data_fashion_mnist = _load_ch3_dataset_fn()  # 从 3.5 节脚本里拿到数据集加载函数
    batch_size = 256  # 设置每次读取的小批量大小为 256 张图片
    train_iter, test_iter = load_data_fashion_mnist(batch_size)  # 加载 Fashion-MNIST 的训练集和测试集

    # 3.6.1 初始化模型参数
    num_inputs = 784  # 每张图片是 28x28=784 个像素，展平后输入特征数就是 784
    num_outputs = 10  # 衣服一共有 10 个类别，所以输出层有 10 个神经元（每个类别对应 1 个输出分数）

    W = torch.normal(0, 0.01, size=(num_inputs, num_outputs), requires_grad=True)  # 随机初始化权重矩阵 W (784行x10列)，开启求导
    b = torch.zeros(num_outputs, requires_grad=True)  # 初始化偏置向量 b (长度10，全0)，开启求导

    # 3.6.5 初始随机权重精度验证
    print('初始测试精度:', evaluate_accuracy(net, test_iter))  # 还没训练前随机瞎猜，10选1测试精度大概在 10% (0.1) 左右

    # 3.6.6 训练
    lr = 0.1  # 设置学习率为 0.1

    def updater(batch_size):  # 定义本节要用的参数更新函数，内部调用 d2l 的 sgd 函数
        return d2l.sgd([W, b], lr, batch_size)  # 按学习率 lr 和批量大小更新参数 W 和 b

    num_epochs = 10  # 设置总共训练 10 轮
    train_ch3(net, train_iter, test_iter, cross_entropy, num_epochs, updater)  # 启动训练！边训练边打印并画曲线

    # 3.6.7 预测
    predict_ch3(net, test_iter)  # 训练结束后，取 6 张测试图片画出真实标签 vs 模型预测标签对比图
    d2l.plt.show()  # 弹出图形窗口展示曲线图和预测对比图

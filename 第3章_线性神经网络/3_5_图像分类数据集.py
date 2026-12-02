# 3.5 图像分类数据集
# 严格复现《动手学深度学习（PyTorch版）》第3章 3.5 节代码

import os  # 导入操作系统路径库，用来拼接本地数据集存放文件夹的路径
import torch  # 导入 PyTorch 主库
import torchvision  # 导入 PyTorch 视觉工具库（里面自带常见图像数据集和图片预处理工具）
from torch.utils import data  # 导入 PyTorch 数据加载器模块 DataLoader
from torchvision import transforms  # 导入图像变换工具（比如把图片转成张量、缩放大小等）
from d2l import torch as d2l  # 导入教材配套工具库 d2l


def get_fashion_mnist_labels(labels):  # @save  # 把数字标签（0~9）翻译成人类看得懂的英文衣物名称
    """返回Fashion-MNIST数据集的文本标签"""
    text_labels = [  # 0 到 9 共 10 个类别分别对应的英文名称列表
        't-shirt', 'trouser', 'pullover', 'dress', 'coat',  # 0:T恤, 1:裤子, 2:套头衫, 3:连衣裙, 4:外套
        'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot',  # 5:凉鞋, 6:衬衫, 7:运动鞋, 8:包, 9:短靴
    ]
    return [text_labels[int(i)] for i in labels]  # 遍历输入的每个数字编号 i，转成整数后查表返回对应的英文标签列表


def show_images(imgs, num_rows, num_cols, titles=None, scale=1.5):  # @save  # 定义批量显示多张图片网格的函数
    """绘制图像列表"""
    figsize = (num_cols * scale, num_rows * scale)  # 根据行数、列数和缩放比例，算出整张大图画布的宽高尺寸
    _, axes = d2l.plt.subplots(num_rows, num_cols, figsize=figsize)  # 创建 num_rows 行 num_cols 列的子图格子，axes 是所有小格子对象
    axes = axes.flatten()  # 把二维网格的格子展平为一维列表，方便后面用一个 for 循环挨个往里塞图
    for i, (ax, img) in enumerate(zip(axes, imgs)):  # 同时遍历格子索引 i、子图格子 ax 和对应的图片 img
        if torch.is_tensor(img):  # 如果图片当前是 PyTorch 张量格式
            # 图片张量
            ax.imshow(img.numpy())  # 先用 .numpy() 转成 NumPy 数组，再交给 matplotlib 显示出来
        else:  # 否则（如果是 Python 的 PIL 图片对象）
            # PIL图片
            ax.imshow(img)  # 直接画出来即可
        ax.axes.get_xaxis().set_visible(False)  # 隐藏每张小图下方的 X 轴刻度线（让图片看起来更干净）
        ax.axes.get_yaxis().set_visible(False)  # 隐藏每张小图左边的 Y 轴刻度线
        if titles:  # 如果传入了标题列表
            ax.set_title(titles[i])  # 给第 i 张小图上方加上对应的文字标题（比如衣物类别名）
    return axes  # 返回所有子图坐标轴对象列表


def get_dataloader_workers():  # @save  # 定义读取数据时使用几个并行子进程
    """使用4个进程来读取数据"""
    return 4  # 返回 4（注：Windows下如果多进程报错，通常可临时改成 0 使用主进程读取）


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")  # 自动拼接出当前脚本同级目录下的 "data" 文件夹绝对路径


def load_data_fashion_mnist(batch_size, resize=None):  # @save  # 封装一键加载 Fashion-MNIST 训练集和测试集的函数
    """下载Fashion-MNIST数据集，然后将其加载到内存中"""
    trans = [transforms.ToTensor()]  # 先准备一个变换列表：ToTensor() 把图片转成浮点张量，并把像素值从 0~255 缩放到 0~1
    if resize:  # 如果调用者传入了 resize 参数（想把 28x28 的图片放大到指定尺寸）
        trans.insert(0, transforms.Resize(resize))  # 在转张量之前（列表第0位）插入一个“调整图片尺寸”的变换
    trans = transforms.Compose(trans)  # 把列表里的所有图片处理步骤串联成一个流水线工具
    mnist_train = torchvision.datasets.FashionMNIST(  # 加载训练集（共 60000 张图片）
        root=DATA_DIR, train=True, transform=trans, download=True  # 存到 DATA_DIR，train=True表示训练集，自动应用变换，没有就下载
    )
    mnist_test = torchvision.datasets.FashionMNIST(  # 加载测试集（共 10000 张图片）
        root=DATA_DIR, train=False, transform=trans, download=True  # train=False表示测试集，其余同上
    )
    return (  # 返回封装好的两个数据读取器元组：(训练集迭代器, 测试集迭代器)
        data.DataLoader(  # 构造训练集 DataLoader
            mnist_train, batch_size, shuffle=True,  # 每次取 batch_size 张，训练时打乱顺序（shuffle=True）
            num_workers=get_dataloader_workers(),  # 使用上面指定的进程数并行读图
        ),
        data.DataLoader(  # 构造测试集 DataLoader
            mnist_test, batch_size, shuffle=False,  # 测试评估时不需要打乱顺序（shuffle=False）
            num_workers=get_dataloader_workers(),  # 同样使用并行进程数读图
        ),
    )


if __name__ == '__main__':  # 只有直接运行本文件时才执行下面代码（被 3.6/3.7 导入时不执行）
    d2l.use_svg_display()  # 设置图片显示格式为矢量图 svg（在 Jupyter 里更清晰，脚本弹窗里也兼容）

    # 3.5.1 读取数据集
    trans = transforms.ToTensor()  # 定义图片转张量（归一化到 0~1）的变换工具
    mnist_train = torchvision.datasets.FashionMNIST(  # 加载 Fashion-MNIST 训练集
        root=DATA_DIR, train=True, transform=trans, download=True  # 指定路径、训练集、变换，若本地没有则自动下载
    )
    mnist_test = torchvision.datasets.FashionMNIST(  # 加载 Fashion-MNIST 测试集
        root=DATA_DIR, train=False, transform=trans, download=True  # 指定路径、测试集、变换，若本地没有则自动下载
    )
    print(len(mnist_train), len(mnist_test))  # 打印训练集数量(60000)和测试集数量(10000)
    print(mnist_train[0][0].shape)  # 打印第 0 张图片张量的形状：[1, 28, 28] 表示 1个灰度通道、高28像素、宽28像素

    X, y = next(iter(data.DataLoader(mnist_train, batch_size=18)))  # 取出前 18 张图片（X）和它们的数字标签（y）
    show_images(X.reshape(18, 28, 28), 2, 9, titles=get_fashion_mnist_labels(y))  # 把形状从(18,1,28,28)压成(18,28,28)，按2行9列画出并标上英文名

    # 3.5.2 读取小批量
    batch_size = 256  # 设置批量大小为 256
    train_iter = data.DataLoader(  # 创建训练集批量读取器
        mnist_train, batch_size, shuffle=True,  # 每次 256 张并随机打乱
        num_workers=get_dataloader_workers(),  # 开启多进程加速读数据
    )
    timer = d2l.Timer()  # 启动计时器，测试把整个训练集读完一遍需要多长时间
    for X, y in train_iter:  # 逐批读取整个训练集（60000 张）
        continue  # 这里只测读取速度，不做训练，直接跳过
    print(f'{timer.stop():.2f} sec')  # 打印完整读取一遍数据集花费的秒数

    # 3.5.3 整合所有组件
    train_iter, test_iter = load_data_fashion_mnist(32, resize=64)  # 测试整合函数：批量32，顺便把图片放大成 64x64
    for X, y in train_iter:  # 取出第一批看看尺寸和数据类型
        print(X.shape, X.dtype, y.shape, y.dtype)  # 应输出 torch.Size([32, 1, 64, 64]) float32 torch.Size([32]) int64
        break  # 打印完第一批就退出循环

    d2l.plt.show()  # 弹出窗口显示前面绘制的 18 张服装小图

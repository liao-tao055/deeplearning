# 3.1 线性回归（3.1.2 矢量化加速 & 3.1.3 正态分布与平方损失）
# 严格复现《动手学深度学习（PyTorch版）》第3章 3.1 节代码

import math  # 导入Python标准数学库（后面会用到圆周率 math.pi 和开平方 math.sqrt）
import time  # 导入时间库，用来记录代码运行耗时
import numpy as np  # 导入科学计算库 NumPy，起别名 np，方便生成数值序列和做数学运算
import torch  # 导入深度学习框架 PyTorch
from d2l import torch as d2l  # 导入教材配套工具库 d2l 的 PyTorch 模块（里面有画图等常用函数）


class Timer:  # @save  # 定义一个“计时器”类，用来统计一段代码跑了多久
    """记录多次运行时间"""

    def __init__(self):  # 构造函数：创建 Timer() 对象时会自动执行这里
        self.times = []  # 创建一个空列表，用来保存每次停止计时得到的耗时
        self.start()  # 创建计时器对象时，顺便自动开始第一次计时

    def start(self):  # 定义“开始计时”的方法
        """启动计时器"""
        self.tik = time.time()  # 记录当前的时间戳（单位：秒），存入 self.tik

    def stop(self):  # 定义“停止计时”的方法
        """停止计时器并将时间记录在列表中"""
        self.times.append(time.time() - self.tik)  # 用“现在的时间 - 开始时间”算出耗时，追加到列表里
        return self.times[-1]  # 返回刚才记录的那一次耗时（列表中最后一个元素）

    def avg(self):  # 定义“求平均耗时”的方法
        """返回平均时间"""
        return sum(self.times) / len(self.times)  # 所有耗时的总和除以次数，得到平均值

    def sum(self):  # 定义“求总耗时”的方法
        """返回时间总和"""
        return sum(self.times)  # 把列表里所有耗时加起来返回

    def cumsum(self):  # 定义“求累计耗时”的方法
        """返回累计时间"""
        return np.array(self.times).cumsum().tolist()  # 转成NumPy数组计算累加和，再转回Python列表


def normal(x, mu, sigma):  # 定义正态分布的概率密度函数，参数分别是：自变量x、均值mu、标准差sigma
    p = 1 / math.sqrt(2 * math.pi * sigma**2)  # 计算正态分布公式前面的系数 1 / sqrt(2πσ²)
    return p * np.exp(-0.5 / sigma**2 * (x - mu) ** 2)  # 乘以指数部分 e^(-(x-μ)²/(2σ²)) 并返回结果


if __name__ == '__main__':  # 只有直接运行本文件时才执行下面缩进的代码（被别的文件导入时不执行）
    # 3.1.2 矢量化加速
    n = 10000  # 设置向量的长度为 10000
    a = torch.ones([n])  # 创建一个长度为 10000、元素全为 1 的 PyTorch 一维张量（向量）a
    b = torch.ones([n])  # 再创建一个长度为 10000、元素全为 1 的向量 b

    c = torch.zeros(n)  # 创建一个长度为 10000、元素全为 0 的向量 c，用来存放结果
    timer = Timer()  # 创建一个计时器对象（同时开始计时）
    for i in range(n):  # 用 Python 的 for 循环从 0 遍历到 9999，每次只算 1 个元素
        c[i] = a[i] + b[i]  # 把向量 a 和 b 的第 i 个元素相加，放进 c 的第 i 个位置
    print(f'for循环耗时: {timer.stop():.5f} sec')  # 停止计时并打印耗时，:.5f 表示保留 5 位小数

    timer.start()  # 重新启动计时器
    d = a + b  # 矢量化写法：直接让两个向量整体相加，底层会一次性并行计算（不用for循环）
    print(f'矢量化加法耗时: {timer.stop():.5f} sec')  # 停止计时并打印矢量化加法的耗时，对比速度差异

    # 3.1.3 正态分布可视化
    x = np.arange(-7, 7, 0.01)  # 生成从 -7 到 7（不含7）、步长为 0.01 的一串等间距数字作为横坐标
    params = [(0, 1), (0, 2), (3, 1)]  # 准备 3 组不同的 (均值mu, 标准差sigma) 参数组合
    d2l.plot(  # 调用 d2l 的画图函数，同时画出 3 条曲线
        x,  # 横坐标数据
        [normal(x, mu, sigma) for mu, sigma in params],  # 列表推导式：分别算出 3 组参数对应的纵坐标曲线
        xlabel='x',  # 设置横轴标题为 'x'
        ylabel='p(x)',  # 设置纵轴标题为 'p(x)'（概率密度）
        figsize=(4.5, 2.5),  # 设置图片宽 4.5 英寸、高 2.5 英寸
        legend=[f'mean {mu}, std {sigma}' for mu, sigma in params],  # 设置每条曲线的图例文字
    )
    d2l.plt.show()  # 在屏幕上弹出窗口显示画好的图像

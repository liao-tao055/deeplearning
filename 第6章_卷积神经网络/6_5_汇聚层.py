# 6.5 汇聚层（池化层） —— 纯 PyTorch 核心实验版
# 不依赖 d2l、不画图，用 6 个直击本质的小实验演示：
# 1) 手写二维汇聚 pool2d（支持 max / avg），验证课本图 6.5.1 的输出 [[4, 5], [7, 8]] 及平均汇聚对比
# 2) 验证“汇聚层抗 1 像素平移抖动”：边缘图右移 1 格后，经 2x2 最大汇聚仍能稳定响应
# 3) 验证填充和步幅：重点实测“默认 stride == kernel_size”及非对称窗口 (2, 3) 的教材原例
# 4) 验证多通道汇聚：各通道独立运算、绝不相加，输出通道数严格等于输入通道数
# 5) 实测两大隐蔽边界细节：MaxPool2d 填充负无穷（负数输入不翻车） vs AvgPool2d 的 count_include_pad
# 6) 实测汇聚层 0 参数特性，并用反向传播打印 MaxPool vs AvgPool 截然不同的梯度分配规律

import torch
from torch import nn


# ==================== 实验 1：手写二维汇聚运算，验证课本图 6.5.1 ====================
def pool2d(X, pool_size, mode='max'):
    """手写二维汇聚层（默认 stride=1, padding=0），mode 支持 'max' 或 'avg'"""
    p_h, p_w = pool_size
    Y = torch.zeros((X.shape[0] - p_h + 1, X.shape[1] - p_w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            window = X[i:i + p_h, j:j + p_w]
            if mode == 'max':
                Y[i, j] = window.max()
            elif mode == 'avg':
                Y[i, j] = window.mean()
    return Y


def demo_basic_pool2d():
    print('================ 实验 1：手写汇聚验证课本图 6.5.1（Max vs Avg） ================')
    X = torch.tensor([[0.0, 1.0, 2.0],
                      [3.0, 4.0, 5.0],
                      [6.0, 7.0, 8.0]])
    Y_max = pool2d(X, (2, 2), mode='max')
    Y_avg = pool2d(X, (2, 2), mode='avg')
    print('2x2 最大汇聚输出（对照图 6.5.1，应为 [[4, 5], [7, 8]]）:\n', Y_max)
    print('2x2 平均汇聚输出（应为 [[2, 3], [5, 6]]）:\n', Y_avg)
    print()


# ==================== 实验 2：实测汇聚层缓解卷积对 1 像素抖动的敏感性 ====================
def demo_shift_robustness():
    print('================ 实验 2：抗 1 像素抖动实测（卷积边缘图 -> 2x2 最大汇聚） ================')
    # 模拟 6.2 节检测出的垂直边缘图（第 1 列为边缘 1），以及画面整体向右抖动 1 像素后的边缘图（第 2 列为 1）
    edge_orig = torch.zeros((1, 1, 4, 6))
    edge_orig[:, :, :, 1] = 1.0

    edge_shift = torch.zeros((1, 1, 4, 6))
    edge_shift[:, :, :, 2] = 1.0

    pool = nn.MaxPool2d(kernel_size=2, stride=1)  # 2x2 窗口，步幅 1
    p_orig = pool(edge_orig)
    p_shift = pool(edge_shift)

    print('原边缘图第 0 行             :', edge_orig[0, 0, 0].tolist())
    print('右移 1 像素后边缘图第 0 行  :', edge_shift[0, 0, 0].tolist(), ' <-- 逐像素重合度为 0！')
    print('原图经 2x2 最大汇聚第 0 行  :', p_orig[0, 0, 0].tolist())
    print('右移图经 2x2 最大汇聚第 0 行:', p_shift[0, 0, 0].tolist(), ' <-- 第 1 列稳稳保持 1.0！\n')


# ==================== 实验 3：填充和步幅（含默认 stride=kernel_size 大坑） ====================
def demo_padding_and_stride():
    print('================ 实验 3：填充、默认步幅与非对称窗口验证 ================')
    # 构造教材经典 4x4 张量：[[0..3], [4..7], [8..11], [12..15]]，升为 4 维 (1, 1, 4, 4)
    X = torch.arange(16, dtype=torch.float32).reshape((1, 1, 4, 4))

    # 3A. 不传 stride 时，PyTorch 默认 stride == kernel_size == 3（不是 1！）
    pool_default = nn.MaxPool2d(kernel_size=3)
    print('3A) nn.MaxPool2d(3) [默认 stride=3, padding=0]:')
    print(f'    输出形状 {tuple(pool_default(X).shape)} -> 数值:\n', pool_default(X))

    # 3B. 手动指定 padding=1（总填充 p=2）, stride=2
    pool_p1_s2 = nn.MaxPool2d(kernel_size=3, padding=1, stride=2)
    print('3B) nn.MaxPool2d(3, padding=1, stride=2) [应为 [[5, 7], [13, 15]]]:')
    print(f'    输出形状 {tuple(pool_p1_s2(X).shape)} -> 数值:\n', pool_p1_s2(X))

    # 3C. 非对称长方形窗口 (2, 3), stride=(2, 3), padding=(0, 1)
    pool_asym = nn.MaxPool2d(kernel_size=(2, 3), stride=(2, 3), padding=(0, 1))
    print('3C) nn.MaxPool2d((2,3), stride=(2,3), padding=(0,1)) [应为 [[5, 7], [13, 15]]]:')
    print(f'    输出形状 {tuple(pool_asym(X).shape)} -> 数值:\n', pool_asym(X))
    print()
    return X


# ==================== 实验 4：多通道汇聚（通道数保持不变，绝不相加） ====================
def demo_multi_channel_pool(X):
    print('================ 实验 4：多通道汇聚（各通道独立算，通道数不变） ================')
    # 沿通道维 dim=1 拼接 X 和 X + 1，得到 2 通道输入 (1, 2, 4, 4)
    X_2c = torch.cat((X, X + 1), dim=1)
    pool = nn.MaxPool2d(kernel_size=3, padding=1, stride=2)
    Y_2c = pool(X_2c)
    print(f'输入形状 {tuple(X_2c.shape)} -> 输出形状 {tuple(Y_2c.shape)} (通道数保持 2 不变!)')
    print('输出两通道结果（通道0: [[5,7],[13,15]]，通道1: [[6,8],[14,16]]）:\n', Y_2c)
    print()


# ==================== 实验 5：负数填充陷阱 & AvgPool2d 的 count_include_pad ====================
def demo_edge_cases():
    print('================ 实验 5：两大隐蔽边界细节实测 ================')
    # 5A. 全负数输入 + MaxPool2d(padding=1)：验证外圈补的是 -inf，而不是 0！
    X_neg = torch.tensor([[[[-5.0, -2.0],
                            [-4.0, -3.0]]]])
    Y_neg_max = nn.MaxPool2d(kernel_size=2, stride=2, padding=1)(X_neg)
    print('5A) 全负数输入 [[-5,-2],[-4,-3]] 过 MaxPool2d(2, stride=2, padding=1):')
    print('    输出全为真实像素本身（没冒出 0！证明 MaxPool 补的是 -inf）:\n', Y_neg_max.squeeze())

    # 5B. AvgPool2d 的 count_include_pad=True（默认，补的 0 计入分母）vs False（只对真实像素求平均）
    X_ones = torch.ones((1, 1, 2, 2)) * 4.0  # 全 4 的 2x2 矩阵
    avg_incl = nn.AvgPool2d(kernel_size=2, stride=2, padding=1, count_include_pad=True)(X_ones)
    avg_excl = nn.AvgPool2d(kernel_size=2, stride=2, padding=1, count_include_pad=False)(X_ones)
    print('5B) 全 4 输入过 AvgPool2d(2, stride=2, padding=1):')
    print(f'    count_include_pad=True (默认，补0算分母: 4/4=1.0) -> 左上角 = {avg_incl[0,0,0,0].item():.1f}')
    print(f'    count_include_pad=False(忽略补0: 4/1=4.0)       -> 左上角 = {avg_excl[0,0,0,0].item():.1f}\n')


# ==================== 实验 6：0 参数验证 & 反向传播梯度路由对比 ====================
def demo_grad_routing():
    print('================ 实验 6：汇聚层 0 参数 & MaxPool vs AvgPool 反向传播梯度 ================')
    max_p = nn.MaxPool2d(kernel_size=2)
    avg_p = nn.AvgPool2d(kernel_size=2)
    print(f'MaxPool2d 参数量: {sum(p.numel() for p in max_p.parameters())} | AvgPool2d 参数量: {sum(p.numel() for p in avg_p.parameters())}')

    # 用同一个 2x2 输入，观察 y.backward() 后输入 X 的梯度分布
    X1 = torch.tensor([[[[1.0, 5.0],
                         [3.0, 2.0]]]], requires_grad=True)
    max_p(X1).sum().backward()

    X2 = torch.tensor([[[[1.0, 5.0],
                         [3.0, 2.0]]]], requires_grad=True)
    avg_p(X2).sum().backward()

    print('输入 [[1, 5], [3, 2]] 过 MaxPool2d 后的梯度（只传给最大值 5 的位置，其余全 0）:\n', X1.grad.squeeze())
    print('输入 [[1, 5], [3, 2]] 过 AvgPool2d 后的梯度（均匀平分，每格 1/4 = 0.25）:\n', X2.grad.squeeze())


if __name__ == '__main__':
    demo_basic_pool2d()
    demo_shift_robustness()
    X_4x4 = demo_padding_and_stride()
    demo_multi_channel_pool(X_4x4)
    demo_edge_cases()
    demo_grad_routing()

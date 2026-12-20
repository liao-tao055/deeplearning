# 6.4 多输入多输出通道 —— 纯 PyTorch 核心实验版
# 不依赖 d2l、不画图，用 5 个直击本质的小实验演示：
# 1) 手写多输入通道互相关 corr2d_multi_in，验证手算结果 [[56, 72], [104, 120]]
# 2) 手写多输入多输出通道互相关 corr2d_multi_in_out，验证 3 通道堆叠手算结果
# 3) 用原生 nn.Conv2d 核对上述结果，重点确认 weight 形状 (out_channels, in_channels, k_h, k_w)
# 4) 验证 1x1 卷积层 100% 严格等价于作用在每个像素位置上的全连接矩阵乘法（corr2d_multi_in_out_1x1）
# 5) 实测 1x1 卷积的工程神技：ResNet 瓶颈结构（Bottleneck）对比直接 3x3 卷积的参数量暴降 8.5 倍

import torch
from torch import nn


# ==================== 基础函数：二维互相关（沿用 6.2） ====================
def corr2d(X, K):
    """单通道二维互相关运算"""
    k_h, k_w = K.shape
    Y = torch.zeros((X.shape[0] - k_h + 1, X.shape[1] - k_w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = (X[i:i + k_h, j:j + k_w] * K).sum()
    return Y


# ==================== 实验 1：多输入通道（各算各的，再逐元素求和） ====================
def corr2d_multi_in(X, K):
    """X 形状: (c_i, H, W)，K 形状: (c_i, k_h, k_w) -> 输出 1 张二维图 (o_h, o_w)"""
    # zip(X, K) 同步遍历每个输入通道的二维图 x 和对应的二维核 k，算完后 sum() 全部相加
    return sum(corr2d(x, k) for x, k in zip(X, K))


def demo_multi_in():
    print('================ 实验 1：多输入通道（2 通道 -> 1 通道，沿输入通道求和） ================')
    X = torch.tensor([
        [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],  # 输入通道 0
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]   # 输入通道 1
    ])
    K = torch.tensor([
        [[0.0, 1.0], [2.0, 3.0]],  # 对应通道 0 的核
        [[1.0, 2.0], [3.0, 4.0]]   # 对应通道 1 的核
    ])
    Y = corr2d_multi_in(X, K)
    print(f'输入 X 形状 {tuple(X.shape)}, 核 K 形状 {tuple(K.shape)} -> 输出 Y 形状 {tuple(Y.shape)}')
    print('输出 Y（应与手算 [[56, 72], [104, 120]] 完全一致）:\n', Y)
    print()
    return X, K


# ==================== 实验 2：多输入多输出通道（沿输出通道堆叠） ====================
def corr2d_multi_in_out(X, K):
    """X 形状: (c_i, H, W)，K 形状: (c_o, c_i, k_h, k_w) -> 输出 (c_o, o_h, o_w)"""
    # 遍历 K 的第 0 维（共 c_o 组三维核），每组算出 1 张二维图，最后用 torch.stack 沿 dim=0 堆叠
    return torch.stack([corr2d_multi_in(X, k) for k in K], dim=0)


def demo_multi_in_out(X, K):
    print('================ 实验 2：多输入多输出通道（2 通道 -> 3 通道，沿输出通道堆叠） ================')
    # 沿第 0 维堆叠 3 组三维核：K、K+1、K+2，形成 4 维张量 (c_o=3, c_i=2, k_h=2, k_w=2)
    K_multi = torch.stack((K, K + 1, K + 2), dim=0)
    Y_multi = corr2d_multi_in_out(X, K_multi)
    print(f'输入 X 形状 {tuple(X.shape)}, 4维核 K_multi 形状 {tuple(K_multi.shape)} -> 输出形状 {tuple(Y_multi.shape)}')
    print('输出 3 张特征图（通道0: [[56,72],[104,120]], 通道1: [[76,100],[148,172]], 通道2: [[96,128],[192,224]]）:\n', Y_multi)
    print()
    return K_multi, Y_multi


# ==================== 实验 3：用原生 nn.Conv2d 交叉验证 ====================
def demo_nn_conv2d_check(X, K_multi, Y_multi):
    print('================ 实验 3：原生 nn.Conv2d 交叉验证 ================')
    conv = nn.Conv2d(in_channels=2, out_channels=3, kernel_size=2, bias=False)
    with torch.no_grad():
        # 注意 weight 形状正好就是 (out_channels=3, in_channels=2, k_h=2, k_w=2)
        conv.weight.copy_(K_multi)
        Y_torch = conv(X.unsqueeze(0)).squeeze(0)  # 补上 batch 维 (1, 2, 3, 3) 跑完再去掉

    max_diff = (Y_torch - Y_multi).abs().max().item()
    print(f'nn.Conv2d.weight 形状: {tuple(conv.weight.shape)} (输出通道在前，输入通道在后)')
    print(f'手写多通道卷积 vs 原生 nn.Conv2d 最大绝对误差: {max_diff:.1e} (完全一致!)\n')


# ==================== 实验 4：1x1 卷积层 == 逐像素全连接矩阵乘法 ====================
def corr2d_multi_in_out_1x1(X, K):
    """用一次纯矩阵乘法（全连接）等价实现 1x1 卷积"""
    c_i, h, w = X.shape
    c_o = K.shape[0]
    # 把每张特征图拉平成行向量：X 变成 (c_i, h*w)，K 去掉 1x1 维度变成 (c_o, c_i)
    X_flat = X.reshape((c_i, h * w))
    W_flat = K.reshape((c_o, c_i))
    # 一次矩阵乘法 W @ X：对每个像素位置的 c_i 维通道向量做相同的线性变换 -> (c_o, h*w)
    Y_flat = torch.matmul(W_flat, X_flat)
    return Y_flat.reshape((c_o, h, w))


def demo_1x1_conv():
    print('================ 实验 4：验证 1x1 卷积严格等价于逐像素全连接 ================')
    # 4A. 先验证文档中的极简数字手算（像素 (0,0) 输入 [1, 2, 3]，权重 [[1,0,-1],[2,1,0]] -> [-2, 4]）
    X_tiny = torch.zeros((3, 2, 2))
    X_tiny[:, 0, 0] = torch.tensor([1.0, 2.0, 3.0])
    W_tiny = torch.tensor([[1.0, 0.0, -1.0],
                           [2.0, 1.0,  0.0]]).reshape(2, 3, 1, 1)
    Y_tiny_fc = corr2d_multi_in_out_1x1(X_tiny, W_tiny)
    print('极简手算核对 —— 像素 (0,0) 的 3 通道 [1, 2, 3] 经 1x1 卷积后变成 2 通道:', Y_tiny_fc[:, 0, 0].tolist(), '(手算应为 [-2.0, 4.0])')

    # 4B. 随机大张量严苛对比：手写普通多通道卷积 vs 全连接矩阵乘法 vs 原生 nn.Conv2d(kernel_size=1)
    torch.manual_seed(42)
    X = torch.normal(0, 1, (3, 3, 3))         # c_i=3, H=3, W=3
    K = torch.normal(0, 1, (2, 3, 1, 1))      # c_o=2, c_i=3, k_h=1, k_w=1

    Y_fc = corr2d_multi_in_out_1x1(X, K)
    Y_conv = corr2d_multi_in_out(X, K)

    conv1x1 = nn.Conv2d(in_channels=3, out_channels=2, kernel_size=1, bias=False)
    with torch.no_grad():
        conv1x1.weight.copy_(K)
        Y_nn = conv1x1(X.unsqueeze(0)).squeeze(0)

    print(f'矩阵乘法实现 vs 普通多通道卷积 最大误差: {(Y_fc - Y_conv).abs().max().item():.2e}')
    print(f'矩阵乘法实现 vs nn.Conv2d(k=1) 最大误差: {(Y_fc - Y_nn).abs().max().item():.2e}\n')


# ==================== 实验 5：1x1 卷积工程降维实战（ResNet 瓶颈块参数量对比） ====================
def demo_bottleneck_savings():
    print('================ 实验 5：1x1 卷积降维威力（256 -> 256 通道） ================')
    # 方案 A：直接用 3x3 卷积做 256 通道 -> 256 通道
    direct_3x3 = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)

    # 方案 B：ResNet 瓶颈结构（先 1x1 压到 64 通道 -> 3x3 卷 64 通道 -> 再 1x1 升回 256 通道）
    bottleneck = nn.Sequential(
        nn.Conv2d(256, 64, kernel_size=1, bias=False),
        nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
        nn.Conv2d(64, 256, kernel_size=1, bias=False)
    )

    p_direct = sum(p.numel() for p in direct_3x3.parameters())
    p_bottle = sum(p.numel() for p in bottleneck.parameters())
    X_demo = torch.randn(1, 256, 14, 14)

    print(f'方案 A（直接 256->256 的 3x3 卷积）  输出形状 {tuple(direct_3x3(X_demo).shape)} | 参数量: {p_direct:,}')
    print(f'方案 B（1x1降维 + 3x3 + 1x1升维）    输出形状 {tuple(bottleneck(X_demo).shape)} | 参数量: {p_bottle:,}')
    print(f'输入输出形状完全一致，但参数量直降 {p_direct / p_bottle:.2f} 倍！')


if __name__ == '__main__':
    X_in, K_in = demo_multi_in()
    K_m, Y_m = demo_multi_in_out(X_in, K_in)
    demo_nn_conv2d_check(X_in, K_m, Y_m)
    demo_1x1_conv()
    demo_bottleneck_savings()

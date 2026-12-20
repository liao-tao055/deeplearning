# 6.1 从全连接层到卷积 —— 纯 PyTorch 核心实验版
# 不依赖 d2l、不画图，用 4 个直击本质的小实验演示：
# 1) 全连接层（nn.Linear）与二维卷积层（nn.Conv2d）的参数量天壤之别
# 2) 验证 6.1 节手算案例：3x3 输入 X + 3x3 卷积核 V（Δ=1）+ 偏置 u=1 -> [H]_(1,1) = 11.0
# 3) 实测“平移不变性（Translation Invariance）”：亮块右移 1 格，特征响应精准右移 1 格
# 4) 多通道卷积层的权重四维形状 (out_channels, in_channels, k_h, k_w) 与偏置形状

import torch
from torch import nn


# ==================== 实验 1：全连接层 vs 二维卷积层参数量对比 ====================
def demo_param_comparison():
    print('================ 实验 1：全连接层 vs 二维卷积层参数量对比 ================')
    # 场景 A：输入输出均为 100x100 单通道灰度图
    fc_gray = nn.Linear(in_features=100 * 100, out_features=100 * 100)
    conv_gray = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3)  # Δ=1 -> 3x3 窗口

    fc_params = sum(p.numel() for p in fc_gray.parameters())
    conv_params = sum(p.numel() for p in conv_gray.parameters())
    print(f'[100x100 单通道] 全连接层参数量  : {fc_params:,}')
    print(f'[100x100 单通道] 3x3 卷积层参数量: {conv_params:,}')
    print(f'参数量相差倍数: {fc_params / conv_params:,.0f} 倍！')

    # 场景 B：真实彩色图常见配置 —— 输入 3 通道（RGB），输出 64 通道，3x3 卷积核
    conv_rgb = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3)
    rgb_params = sum(p.numel() for p in conv_rgb.parameters())
    print(f'\n[任意分辨率 3通道->64通道] 3x3 卷积层参数量: {rgb_params:,}')
    print(f'  其中权重 weight = 64 * 3 * 3 * 3 = {conv_rgb.weight.numel():,}，偏置 bias = {conv_rgb.bias.numel()}')
    print()


# ==================== 实验 2：验证 6.1 节手算公式 [H]_(1,1) = 11.0 ====================
def demo_hand_calc():
    print('================ 实验 2：验证 6.1 节手算案例 [H]_(1,1) ================')
    # nn.Conv2d 要求输入为 4 维张量：(batch_size 批量大小, in_channels 输入通道, H 高, W 宽)
    X = torch.tensor([
        [1., 2., 0.],
        [3., 4., 1.],
        [0., 2., 5.]
    ]).reshape(1, 1, 3, 3)

    # 权重为 4 维张量：(out_channels 输出通道, in_channels 输入通道, k_h 核高, k_w 核宽)
    V = torch.tensor([
        [0.,  1.,  0.],
        [1.,  2., -1.],
        [0., -1.,  0.]
    ]).reshape(1, 1, 3, 3)

    conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3)
    with torch.no_grad():  # 临时关闭梯度追踪，手动写入指定参数
        conv.weight.copy_(V)
        conv.bias.fill_(1.0)  # 标量偏置 u = 1.0
        H = conv(X)

    print(f'输入 X 形状: {tuple(X.shape)} -> 输出 H 形状: {tuple(H.shape)}')
    print(f'PyTorch 算出 [H]_(1,1) = {H.item():.1f} （与手算结果 1 + 10 = 11.0 完全一致）\n')


# ==================== 实验 3：直观验证“平移不变性（Translation Invariance）” ====================
def demo_translation_invariance():
    print('================ 实验 3：验证平移不变性（权重共享的效果） ================')
    # 构造两张 5x5 图像：图 1 左边有一块 2x2 亮块，图 2 把同一亮块整体向右平移 1 格
    X_left = torch.zeros((1, 1, 5, 5))
    X_left[0, 0, 1:3, 1:3] = 1.0  # 亮块在行 1~2、列 1~2

    X_right = torch.zeros((1, 1, 5, 5))
    X_right[0, 0, 1:3, 2:4] = 1.0  # 亮块整体右移 1 格：行 1~2、列 2~3

    # 构造一个专门匹配 2x2 亮块的全 1 卷积核（无偏置）
    detector = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=2, bias=False)
    with torch.no_grad():
        detector.weight.fill_(1.0)
        Y_left = detector(X_left)
        Y_right = detector(X_right)

    print('原图亮块在 (列 1~2) 时的特征图 Y_left（最高值 4.0 出现在第 1 列）:')
    print(Y_left.squeeze())
    print('亮块右移 1 格到 (列 2~3) 时的特征图 Y_right（最高值 4.0 精准右移到第 2 列）:')
    print(Y_right.squeeze())
    print()


# ==================== 实验 4：多通道公式的张量形状核对 ====================
def demo_multichannel_shape():
    print('================ 实验 4：多输入多输出通道的张量形状核对 ================')
    # 模拟 1 张 3 通道（RGB）的 10x10 图片
    X_rgb = torch.randn(1, 3, 10, 10)
    # 设定输出 5 个通道（相当于配备 5 套不同的 3 通道特征侦探），核大小 3x3
    conv = nn.Conv2d(in_channels=3, out_channels=5, kernel_size=3)
    H = conv(X_rgb)

    print(f'输入图像 X 形状 (N, C_in, H, W)            : {tuple(X_rgb.shape)}')
    print(f'卷积核权重 weight 形状 (C_out, C_in, kh, kw): {tuple(conv.weight.shape)}')
    print(f'偏置 bias 形状 (C_out,)                     : {tuple(conv.bias.shape)}  <-- 每个输出通道对应 1 个标量偏置 u_d')
    print(f'输出特征图 H 形状 (N, C_out, H_out, W_out)  : {tuple(H.shape)}')


if __name__ == '__main__':
    demo_param_comparison()
    demo_hand_calc()
    demo_translation_invariance()
    demo_multichannel_shape()

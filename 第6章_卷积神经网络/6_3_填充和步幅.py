# 6.3 填充和步幅 —— 纯 PyTorch 核心实验版
# 不依赖 d2l、不画图，用 5 个直击本质的小实验演示：
# 1) 验证手算案例：3x3 输入 + 2x2 核 + 单边 padding=1（总 p=2）+ stride=2 -> [[0, 8], [21, 43]]
# 2) 验证“填充保尺寸”：奇数核（3x3）与长方形奇数核（5x3）如何精准保持输出高宽不变
# 3) 验证“步幅降采样”与教材 4 组经典非对称配置的输出形状公式
# 4) 验证“偶数卷积核无法用对称整数 padding 保尺寸”的踩坑点，及 padding='same' / F.pad 解法
# 5) 直观对比连续 10 层 3x3 卷积“无填充缩水消失” vs “padding=1 保持原尺寸”

import torch
from torch import nn
from torch.nn import functional as F


def comp_conv2d(conv2d, X):
    """辅助函数：把二维矩阵 X 升成 4 维 (1, 1, H, W) 跑完卷积，再去掉前两维返回二维输出"""
    X_4d = X.reshape((1, 1) + X.shape)
    Y_4d = conv2d(X_4d)
    return Y_4d.reshape(Y_4d.shape[2:])


# ==================== 实验 1：验证手算案例（padding=1, stride=2） ====================
def demo_hand_calc():
    print('================ 实验 1：手算案例数值验证（padding=1, stride=2） ================')
    X = torch.tensor([[0.0, 1.0, 2.0],
                      [3.0, 4.0, 5.0],
                      [6.0, 7.0, 8.0]])
    K = torch.tensor([[0.0, 1.0],
                      [2.0, 3.0]])

    # 注意：PyTorch 的 padding=1 是单边填充 1 行/列，即书本公式里的总填充 p_h = 2, p_w = 2！
    conv = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=2, padding=1, stride=2, bias=False)
    with torch.no_grad():
        conv.weight.copy_(K.reshape(1, 1, 2, 2))
        Y = comp_conv2d(conv, X)

    print(f'输入形状 {tuple(X.shape)}, 核 2x2, 单边 padding=1 (总p=2), stride=2 -> 输出形状 {tuple(Y.shape)}')
    print('输出特征图 Y（应与手算 [[0, 8], [21, 43]] 完全一致）:\n', Y)
    print()


# ==================== 实验 2：填充保尺寸（奇数正方形核 & 长方形核） ====================
def demo_padding_keep_shape():
    print('================ 实验 2：填充如何保持输入输出尺寸完全一致 ================')
    X = torch.rand(size=(8, 8))

    # 2A. 3x3 卷积核：需要总填充 p_h=p_w=3-1=2 -> PyTorch 单边 padding=1
    conv1 = nn.Conv2d(1, 1, kernel_size=3, padding=1)
    # 2B. 5x3 长方形核：总填充 p_h=5-1=4, p_w=3-1=2 -> PyTorch 单边 padding=(2, 1)
    conv2 = nn.Conv2d(1, 1, kernel_size=(5, 3), padding=(2, 1))

    print(f'输入 8x8 -> 核 3x3, padding=1       -> 输出形状: {tuple(comp_conv2d(conv1, X).shape)}')
    print(f'输入 8x8 -> 核 (5,3), padding=(2,1) -> 输出形状: {tuple(comp_conv2d(conv2, X).shape)}')
    print()


# ==================== 实验 3：步幅降采样 & 非对称万能公式验证 ====================
def demo_stride_and_formula():
    print('================ 实验 3：步幅降采样与万能输出尺寸公式验证 ================')
    X = torch.rand(size=(8, 8))

    # 3A. 核 3x3, 单边 padding=1 (p=2), stride=2 -> 高宽精准减半：floor((8-3+2+2)/2) = 4
    conv_half = nn.Conv2d(1, 1, kernel_size=3, padding=1, stride=2)
    print(f'核 3x3, padding=1, stride=2             -> 输出形状: {tuple(comp_conv2d(conv_half, X).shape)} (公式: 4x4)')

    # 3B. 教材经典非对称配置：核 (3,5), 单边 padding=(0,1) 即 p=(0,2), stride=(3,4)
    #     高: floor((8 - 3 + 0 + 3) / 3) = floor(8/3) = 2
    #     宽: floor((8 - 5 + 2 + 4) / 4) = floor(9/4) = 2
    conv_asym = nn.Conv2d(1, 1, kernel_size=(3, 5), padding=(0, 1), stride=(3, 4))
    print(f'核 (3,5), padding=(0,1), stride=(3,4)   -> 输出形状: {tuple(comp_conv2d(conv_asym, X).shape)} (公式: 2x2)')
    print()


# ==================== 实验 4：偶数卷积核的对称填充坑 & 解法 ====================
def demo_even_kernel_pitfall():
    print('================ 实验 4：偶数核（如 4x4）的对称填充坑与两种解法 ================')
    X = torch.rand(size=(8, 8))

    # 4x4 核想保尺寸需要总填充 p=4-1=3（奇数），对称整数 padding 永远凑不出 3！
    conv_p1 = nn.Conv2d(1, 1, kernel_size=4, padding=1)  # 总填充 2 -> 输出 7x7（小了1格）
    conv_p2 = nn.Conv2d(1, 1, kernel_size=4, padding=2)  # 总填充 4 -> 输出 9x9（大了1格）
    print(f'偶数核 4x4 + padding=1 (总p=2) -> 输出: {tuple(comp_conv2d(conv_p1, X).shape)} (缩了1格)')
    print(f'偶数核 4x4 + padding=2 (总p=4) -> 输出: {tuple(comp_conv2d(conv_p2, X).shape)} (大了1格)')

    # 解法 1：PyTorch 内置 padding='same'（自动非对称补 0，仅支持 stride=1）
    conv_same = nn.Conv2d(1, 1, kernel_size=4, padding='same')
    print(f"解法 1：padding='same'         -> 输出: {tuple(comp_conv2d(conv_same, X).shape)} (完美保尺寸)")

    # 解法 2：手动 F.pad 指定四边 (左=1, 右=2, 上=1, 下=2)，总填充 3，再接 padding=0 卷积
    X_pad = F.pad(X.reshape(1, 1, 8, 8), pad=(1, 2, 1, 2), mode='constant', value=0.0)
    conv_no_pad = nn.Conv2d(1, 1, kernel_size=4, padding=0)
    Y_manual = conv_no_pad(X_pad).reshape(8, 8)
    print(f'解法 2：手动 F.pad(1,2,1,2)    -> 输出: {tuple(Y_manual.shape)} (完美保尺寸)')
    print()


# ==================== 实验 5：连续 10 层 3x3 卷积，对比无填充 vs 有填充 ====================
def demo_deep_shrink():
    print('================ 实验 5：连续 10 层 3x3 卷积的尺寸命运对比 ================')
    X_no_pad = torch.rand(1, 1, 28, 28)
    X_padded = torch.rand(1, 1, 28, 28)

    conv_no_pad = nn.Conv2d(1, 1, kernel_size=3, padding=0)
    conv_padded = nn.Conv2d(1, 1, kernel_size=3, padding=1)

    with torch.no_grad():
        for layer_idx in range(1, 11):
            X_no_pad = conv_no_pad(X_no_pad)
            X_padded = conv_padded(X_padded)
    print(f'初始 28x28 经 10 层 3x3 卷积（无填充 padding=0）-> 缩水为: {tuple(X_no_pad.shape[2:])} (面积仅剩原图的 {8*8/(28*28)*100:.1f}%!)')
    print(f'初始 28x28 经 10 层 3x3 卷积（有填充 padding=1）-> 保持为: {tuple(X_padded.shape[2:])} (100% 完整保留)')


if __name__ == '__main__':
    demo_hand_calc()
    demo_padding_keep_shape()
    demo_stride_and_formula()
    demo_even_kernel_pitfall()
    demo_deep_shrink()

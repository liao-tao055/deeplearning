# 6.2 图像卷积 —— 纯 PyTorch 核心实验版
# 不依赖 d2l、不画图，用 5 个直击本质的小实验演示：
# 1) 手写二维互相关函数 corr2d，验证 3x3 输入与 2x2 核的手算结果 [[19, 25], [37, 43]]
# 2) 自定义二维卷积层 Conv2D（继承 nn.Module，包含可学习参数 weight 与 bias）
# 3) 手工卷积核 K=[1, -1] 检测垂直边缘，并验证对转置图（水平边缘）失效
# 4) 使用原生 nn.Conv2d 通过梯度下降，从随机权重自动学习出 [1, -1] 卷积核
# 5) 实测“数学严格卷积 vs 互相关”等价性 + 用反向传播梯度直观验证两层卷积的感受野扩大

import torch
from torch import nn


# ==================== 核心函数：手写二维互相关运算 ====================
def corr2d(X, K):
    """计算二维互相关运算（输入 X 和卷积核 K 均为二维张量）"""
    k_h, k_w = K.shape
    # 输出尺寸公式：(n_h - k_h + 1) x (n_w - k_w + 1)
    Y = torch.zeros((X.shape[0] - k_h + 1, X.shape[1] - k_w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            # 取出滑动窗口，与卷积核逐元素相乘（*）再全部求和（.sum()）
            Y[i, j] = (X[i:i + k_h, j:j + k_w] * K).sum()
    return Y


# ==================== 实验 1：手算验证 corr2d ====================
def demo_corr2d():
    print('================ 实验 1：二维互相关运算手算验证 ================')
    X = torch.tensor([[0.0, 1.0, 2.0],
                      [3.0, 4.0, 5.0],
                      [6.0, 7.0, 8.0]])
    K = torch.tensor([[0.0, 1.0],
                      [2.0, 3.0]])
    Y = corr2d(X, K)
    print(f'输入形状 {tuple(X.shape)}, 核形状 {tuple(K.shape)} -> 输出形状 {tuple(Y.shape)}')
    print('输出特征图 Y（应为 [[19, 25], [37, 43]]）:\n', Y)
    print()


# ==================== 实验 2：自定义二维卷积层 Conv2D ====================
class Conv2D(nn.Module):
    """手写最基础的二维卷积层（含可学习卷积核 weight 与标量偏置 bias）"""
    def __init__(self, kernel_size):
        super().__init__()
        self.weight = nn.Parameter(torch.rand(kernel_size))  # 登记为可学习权重参数
        self.bias = nn.Parameter(torch.zeros(1))             # 登记为可学习标量偏置

    def forward(self, x):
        return corr2d(x, self.weight) + self.bias


def demo_custom_conv2d():
    print('================ 实验 2：自定义二维卷积层 Conv2D ================')
    torch.manual_seed(42)
    layer = Conv2D(kernel_size=(2, 2))
    X = torch.tensor([[0.0, 1.0, 2.0],
                      [3.0, 4.0, 5.0],
                      [6.0, 7.0, 8.0]])
    Y = layer(X)
    print('自定义层登记到的参数名与形状:')
    for name, param in layer.named_parameters():
        print(f'  {name:8s} -> {tuple(param.shape)}')
    print('前向输出 Y:\n', Y)
    print()


# ==================== 实验 3：手工卷积核检测图像边缘 ====================
def demo_edge_detection():
    print('================ 实验 3：手工卷积核检测黑白垂直边缘 ================')
    X = torch.ones((6, 8))
    X[:, 2:6] = 0.0  # 中间 4 列为黑（0），左右两列为白（1）
    K = torch.tensor([[1.0, -1.0]])  # 1x2 水平差分核：左像素减右像素

    Y = corr2d(X, K)
    print('原始图像 X（第 0 行）        :', X[0].tolist())
    print('边缘检测输出 Y（第 0 行）    :', Y[0].tolist(), ' <-- 1=白转黑左边缘, -1=黑转白右边缘')

    # 把图片转置：竖条变横条，测试同一个 K=[1, -1] 是否还能检测到边缘
    Y_transposed = corr2d(X.t(), K)
    print('转置图 X^T（横边缘）检测绝对值之和:', Y_transposed.abs().sum().item(), ' <-- 全部为 0，说明 [1, -1] 对水平边缘失明！')
    print()
    return X, Y


# ==================== 实验 4：用原生 nn.Conv2d 自动学习卷积核 ====================
def demo_learn_kernel(X, Y):
    print('================ 实验 4：通过梯度下降自动学习卷积核 [1, -1] ================')
    torch.manual_seed(0)
    # 构造 1 输入通道、1 输出通道、1x2 卷积核的二维卷积层（暂不设偏置，方便观察权重收敛）
    conv2d = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=(1, 2), bias=False)

    # PyTorch 的 nn.Conv2d 要求 4 维张量：(批量大小, 通道数, 高, 宽)
    X_4d = X.reshape((1, 1, 6, 8))
    Y_4d = Y.reshape((1, 1, 6, 7))
    lr = 2e-2  # 学习率（learning rate）

    for epoch in range(1, 16):
        Y_hat = conv2d(X_4d)                  # 前向传播
        loss = ((Y_hat - Y_4d) ** 2).sum()    # 平方误差总和
        conv2d.zero_grad()                    # 梯度清零
        loss.backward()                       # 反向传播算梯度
        with torch.no_grad():
            conv2d.weight -= lr * conv2d.weight.grad
        if epoch % 3 == 0:
            w = conv2d.weight.data.reshape(2).tolist()
            print(f'epoch {epoch:2d} | loss = {loss.item():.6f} | 学到的核 = [{w[0]:+.4f}, {w[1]:+.4f}]')
    print()


# ==================== 实验 5：严格卷积等价性 + 感受野扩大验证 ====================
def demo_equivalence_and_receptive_field():
    print('================ 实验 5：严格卷积等价性 & 两层卷积感受野验证 ================')
    # 5A. 严格数学卷积（把核旋转 180°）等价于对翻转后的核做互相关
    X = torch.tensor([[0.0, 1.0, 2.0],
                      [3.0, 4.0, 5.0],
                      [6.0, 7.0, 8.0]])
    K = torch.tensor([[0.0, 1.0],
                      [2.0, 3.0]])
    K_flipped = torch.flip(K, dims=[0, 1])  # 上下翻转(dim=0) + 左右翻转(dim=1) = 旋转 180°
    print('原核 K:\n', K)
    print('旋转 180° 后的核 K_flipped:\n', K_flipped)
    print('若用严格卷积算 (X, K_flipped)，结果与互相关 corr2d(X, K) 完全一致:\n', corr2d(X, torch.flip(K_flipped, dims=[0, 1])))

    # 5B. 用梯度追踪直观验证感受野（Receptive Field）：
    # 一张 5x5 输入图，连续经过两层 2x2 卷积（全 1 核）得到 3x3 输出 Z
    # 取 Z 的左上角单点 Z[0, 0] 做反向传播，凡是 X.grad != 0 的像素，都落在 Z[0, 0] 的感受野内！
    X_rf = torch.ones((1, 1, 5, 5), requires_grad=True)
    conv1 = nn.Conv2d(1, 1, kernel_size=2, bias=False)
    conv2 = nn.Conv2d(1, 1, kernel_size=2, bias=False)
    with torch.no_grad():
        conv1.weight.fill_(1.0)
        conv2.weight.fill_(1.0)

    Y_rf = conv1(X_rf)   # 形状 5x5 -> 4x4（每个点感受野 = 2x2）
    Z_rf = conv2(Y_rf)   # 形状 4x4 -> 3x3（每个点感受野 = 2+2-1 = 3x3）
    Z_rf[0, 0, 0, 0].backward()  # 只对输出左上角单个元素求偏导

    print(f'\n感受野验证：输入 {tuple(X_rf.shape)} -> 第1层 {tuple(Y_rf.shape)} -> 第2层 {tuple(Z_rf.shape)}')
    print('输出点 Z[0, 0] 对原始 5x5 输入图 X 的梯度（非 0 区域恰好是左上角 3x3，即感受野大小 = 3x3）:')
    print(X_rf.grad.squeeze())


if __name__ == '__main__':
    demo_corr2d()
    demo_custom_conv2d()
    X_img, Y_edge = demo_edge_detection()
    demo_learn_kernel(X_img, Y_edge)
    demo_equivalence_and_receptive_field()

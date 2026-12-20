# 4.7 前向传播、反向传播和计算图
# 严格对应《动手学深度学习（PyTorch版）》第4章 4.7 节公式 (4.7.1)~(4.7.14)
# 1) 用具体小数字手算核对带 L2 正则化的单隐藏层 MLP 前向/反向传播（误差 0.0）
# 2) 量化演示 4.7.4：为什么“训练（保存中间变量）”比“预测（torch.no_grad）”更耗内存/显存

import torch  # 导入 PyTorch 主库


def verify_section_4_7_equations():
    """严格按课本 4.7.1~4.7.3 列向量记号，用具体数字核对全部 14 个公式"""
    # 输入列向量 x: 形状 (d=3, 1)
    x = torch.tensor([[1.0],
                      [2.0],
                      [-1.0]])

    # 隐藏层权重 W1: 形状 (h=2, d=3) —— 注意：课本 4.7 采用列向量记号，与 nn.Linear.weight 形状一致！
    W1 = torch.tensor([
        [0.5, 0.5, -0.5],   # 隐藏神经元 1 的权重
        [-0.5, 0.2, 0.5],   # 隐藏神经元 2 的权重
    ], requires_grad=True)

    # 输出层权重 W2: 形状 (q=2, h=2)
    W2 = torch.tensor([
        [0.3, 0.5],         # 输出 1 的权重
        [0.2, -0.5],        # 输出 2 的权重
    ], requires_grad=True)

    # 真实标签列向量 y: 形状 (q=2, 1)，以及 L2 正则化超参数 lambd
    y = torch.tensor([[1.0],
                      [0.0]])
    lambd = 0.2

    # ==================== 4.7.1 前向传播 (式 4.7.1 ~ 4.7.6) ====================
    z = W1 @ x                                                # (4.7.1) 形状 (2, 1)
    h = torch.relu(z)                                         # (4.7.2) 形状 (2, 1)
    o = W2 @ h                                                # (4.7.3) 形状 (2, 1)
    L = 0.5 * ((o - y) ** 2).sum()                            # (4.7.4) 预测损失（标量）
    s = 0.5 * lambd * ((W1 ** 2).sum() + (W2 ** 2).sum())     # (4.7.5) L2 正则项（Frobenius范数平方）
    J = L + s                                                 # (4.7.6) 目标函数（标量）

    # 用 PyTorch 自动微分算出标准答案
    J.backward()

    # ==================== 4.7.3 手推反向传播 (式 4.7.8 ~ 4.7.14) ====================
    dJ_dL = 1.0                                               # (4.7.8)
    dJ_ds = 1.0                                               # (4.7.8)
    dJ_do = dJ_dL * (o - y)                                   # (4.7.9) 形状 (2, 1)
    ds_dW1 = lambd * W1                                       # (4.7.10) 形状 (2, 3)
    ds_dW2 = lambd * W2                                       # (4.7.10) 形状 (2, 2)
    dJ_dW2 = dJ_do @ h.T + dJ_ds * ds_dW2                     # (4.7.11) 形状 (2, 2) = 预测分支 + 正则分支
    dJ_dh = W2.T @ dJ_do                                      # (4.7.12) 形状 (2, 1)
    dJ_dz = dJ_dh * (z > 0).float()                           # (4.7.13) 形状 (2, 1) 逐元素乘 ReLU 导数
    dJ_dW1 = dJ_dz @ x.T + dJ_ds * ds_dW1                     # (4.7.14) 形状 (2, 3) = 预测分支 + 正则分支

    print('================ 一、4.7.1 前向传播逐项结果 ================')
    print('z = W1 @ x =\n', z.detach().numpy().round(4))
    print('h = ReLU(z) =\n', h.detach().numpy().round(4))
    print('o = W2 @ h =\n', o.detach().numpy().round(4))
    print(f'L (预测损失) = {L.item():.4f}')
    print(f's (L2正则项) = {s.item():.4f}')
    print(f'J = L + s (总目标函数) = {J.item():.4f}')

    print('\n================ 二、4.7.3 反向传播逐项结果 ================')
    print('dJ/do (式4.7.9) =\n', dJ_do.detach().numpy().round(4))
    print('ds/dW2 = lambd * W2 (式4.7.10) =\n', ds_dW2.detach().numpy().round(4))
    print('dJ/dW2 仅预测路径 (dJ/do @ h.T) =\n', (dJ_do @ h.T).detach().numpy().round(4))
    print('dJ/dW2 完整梯度 (式4.7.11) =\n', dJ_dW2.detach().numpy().round(4))
    print('dJ/dh (式4.7.12) =\n', dJ_dh.detach().numpy().round(4))
    print('dJ/dz (式4.7.13) =\n', dJ_dz.detach().numpy().round(4))
    print('ds/dW1 = lambd * W1 (式4.7.10) =\n', ds_dW1.detach().numpy().round(4))
    print('dJ/dW1 仅预测路径 (dJ/dz @ x.T) =\n', (dJ_dz @ x.T).detach().numpy().round(4))
    print('dJ/dW1 完整梯度 (式4.7.14) =\n', dJ_dW1.detach().numpy().round(4))

    print('\n================ 三、手推公式 vs PyTorch J.backward() 核对 ================')
    print(f'W2 梯度最大误差: {(dJ_dW2 - W2.grad).abs().max().item():.1e}')
    print(f'W1 梯度最大误差: {(dJ_dW1 - W1.grad).abs().max().item():.1e}')


def demo_memory_usage_4_7_4():
    """4.7.4 直观估算：训练（保存全部中间激活值） vs 预测（torch.no_grad 随算随丢）的内存差异"""
    print('\n================ 四、4.7.4 训练 vs 预测 的内存占用估算 ================')
    # 假设一个 10 层全连接网络，每层宽 1024，数据类型 float32（每个数占 4 字节）
    num_layers = 10
    width = 1024
    bytes_per_float32 = 4

    # 1. 模型参数本身占用的内存：10 层 * (1024 * 1024) * 4 字节
    param_mb = num_layers * width * width * bytes_per_float32 / (1024 ** 2)

    for batch_size in [32, 256, 2048]:
        # 训练时：前向传播必须把每一层的 z 和 h（2 份中间激活）全都留在内存里，等反向传播用完才能释放！
        train_act_mb = num_layers * 2 * batch_size * width * bytes_per_float32 / (1024 ** 2)
        # 预测时（with torch.no_grad()）：算完第 l 层后，第 l-1 层的激活值立刻释放，只需保留当前 1 层的缓存！
        infer_act_mb = 1 * batch_size * width * bytes_per_float32 / (1024 ** 2)
        print(
            f'batch_size={batch_size:4d} | 模型参数={param_mb:5.1f} MB | '
            f'训练缓存中间变量={train_act_mb:6.1f} MB vs 预测缓存={infer_act_mb:5.1f} MB '
            f'(训练多占 {train_act_mb / infer_act_mb:.0f} 倍激活内存!)'
        )


if __name__ == '__main__':
    verify_section_4_7_equations()
    demo_memory_usage_4_7_4()

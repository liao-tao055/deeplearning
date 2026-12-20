# 4.1 补充实战：10 -> 6 -> 3 -> 2 网络的前向/反向传播手算核对 & 四大梯度问题定量对比
# 配合教学推导使用，确保每一行手算公式与 PyTorch 自动微分结果误差为 0

import torch  # 导入 PyTorch 主库


def build_example_network():
    """构造 1 个样本、输入10 -> 隐藏层1(6) -> 隐藏层2(3) -> 输出(2) 的手算示例"""
    # 输入特征 x，形状 (1, 10)：前5个特征有值，后5个特征为0（方便观察特征为0时对应权重梯度也为0）
    x = torch.tensor([[1.0, 2.0, -1.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

    # 第1层权重 W1，形状 (10, 6)，偏置 b1，形状 (1, 6)
    W1 = torch.tensor([
        [ 0.5, -0.5,  0.2,  0.0,  0.4, -0.2],  # 对应 x1 = 1.0
        [ 0.5,  0.2, -0.4,  0.5,  0.2, -0.5],  # 对应 x2 = 2.0
        [-0.5,  0.5,  0.0,  0.2, -0.2,  0.2],  # 对应 x3 = -1.0
        [ 0.0,  0.4,  0.4, -0.4,  0.4,  0.0],  # 对应 x4 = 0.5
        [ 0.0,  0.0,  0.2,  0.2, -0.2,  0.0],  # 对应 x5 = 1.0
        [ 0.1,  0.1,  0.1,  0.1,  0.1,  0.1],  # 对应 x6 = 0.0
        [ 0.1,  0.1,  0.1,  0.1,  0.1,  0.1],  # 对应 x7 = 0.0
        [ 0.1,  0.1,  0.1,  0.1,  0.1,  0.1],  # 对应 x8 = 0.0
        [ 0.1,  0.1,  0.1,  0.1,  0.1,  0.1],  # 对应 x9 = 0.0
        [ 0.1,  0.1,  0.1,  0.1,  0.1,  0.1],  # 对应 x10 = 0.0
    ], requires_grad=True)
    b1 = torch.zeros(1, 6, requires_grad=True)

    # 第2层权重 W2，形状 (6, 3)，偏置 b2，形状 (1, 3)
    W2 = torch.tensor([
        [ 0.5, -0.5,  0.5],  # 对应隐藏层1神经元1
        [ 0.2,  0.5, -0.5],  # 对应隐藏层1神经元2
        [ 0.5,  0.0,  0.5],  # 对应隐藏层1神经元3
        [-0.5,  0.5,  0.0],  # 对应隐藏层1神经元4
        [ 0.4,  0.2, -0.5],  # 对应隐藏层1神经元5
        [ 0.4,  0.4,  0.4],  # 对应隐藏层1神经元6
    ], requires_grad=True)
    b2 = torch.zeros(1, 3, requires_grad=True)

    # 输出层权重 W3，形状 (3, 2)，偏置 b3，形状 (1, 2)
    W3 = torch.tensor([
        [ 0.5,  0.2],  # 对应隐藏层2神经元1
        [ 0.4, -0.6],  # 对应隐藏层2神经元2
        [ 0.2,  0.4],  # 对应隐藏层2神经元3
    ], requires_grad=True)
    b3 = torch.zeros(1, 2, requires_grad=True)

    # 真实标签 y，形状 (1, 2)
    y = torch.tensor([[1.0, 0.0]])
    return x, W1, b1, W2, b2, W3, b3, y


def verify_manual_backprop():
    """逐行核对：手推反向传播公式 vs PyTorch 的 L.backward()"""
    x, W1, b1, W2, b2, W3, b3, y = build_example_network()

    # ---------------- 1. 前向传播 ----------------
    z1 = x @ W1 + b1       # (1, 10) @ (10, 6) -> (1, 6)
    a1 = torch.relu(z1)    # (1, 6)
    z2 = a1 @ W2 + b2      # (1, 6)  @ (6, 3)  -> (1, 3)
    a2 = torch.relu(z2)    # (1, 3)
    o = a2 @ W3 + b3       # (1, 3)  @ (3, 2)  -> (1, 2)
    L = 0.5 * ((o - y) ** 2).sum()  # 标量损失 L = 0.5 * [(o1-y1)^2 + (o2-y2)^2]

    # ---------------- 2. 用 PyTorch 自动微分求标准答案 ----------------
    L.backward()

    # ---------------- 3. 用我们手推的公式手动算一遍 ----------------
    dL_do = o - y                             # (1, 2) 出口误差
    dL_dW3 = a2.T @ dL_do                     # (3, 1) @ (1, 2) -> (3, 2)
    dL_db3 = dL_do                            # (1, 2)

    dL_da2 = dL_do @ W3.T                     # (1, 2) @ (2, 3) -> (1, 3)
    dL_dz2 = dL_da2 * (z2 > 0).float()        # (1, 3) 逐元素乘 ReLU 导数掩码
    dL_dW2 = a1.T @ dL_dz2                    # (6, 1) @ (1, 3) -> (6, 3)
    dL_db2 = dL_dz2                           # (1, 3)

    dL_da1 = dL_dz2 @ W2.T                    # (1, 3) @ (3, 6) -> (1, 6)
    dL_dz1 = dL_da1 * (z1 > 0).float()        # (1, 6) 逐元素乘 ReLU 导数掩码
    dL_dW1 = x.T @ dL_dz1                     # (10, 1) @ (1, 6) -> (10, 6)
    dL_db1 = dL_dz1                           # (1, 6)

    print('================ 一、前向传播结果 ================')
    print('z1 =', z1.detach().numpy().round(4))
    print('a1 =', a1.detach().numpy().round(4))
    print('z2 =', z2.detach().numpy().round(4))
    print('a2 =', a2.detach().numpy().round(4))
    print('o  =', o.detach().numpy().round(4))
    print('L  =', round(L.item(), 4))

    print('\n================ 二、反向传播中间梯度 ================')
    print('dL/do  =', dL_do.detach().numpy().round(4))
    print('dL/da2 =', dL_da2.detach().numpy().round(4))
    print('dL/dz2 =', dL_dz2.detach().numpy().round(4))
    print('dL/da1 =', dL_da1.detach().numpy().round(4))
    print('dL/dz1 =', dL_dz1.detach().numpy().round(4))

    print('\n================ 三、手推公式 vs PyTorch 自动微分误差 ================')
    print(f'W3 最大误差: {(dL_dW3 - W3.grad).abs().max().item():.1e}')
    print(f'b3 最大误差: {(dL_db3 - b3.grad).abs().max().item():.1e}')
    print(f'W2 最大误差: {(dL_dW2 - W2.grad).abs().max().item():.1e}')
    print(f'b2 最大误差: {(dL_db2 - b2.grad).abs().max().item():.1e}')
    print(f'W1 最大误差: {(dL_dW1 - W1.grad).abs().max().item():.1e}')
    print(f'b1 最大误差: {(dL_db1 - b1.grad).abs().max().item():.1e}')


def compare_four_problems():
    """在同一个 10->6->3->2 网络上，定量对比四大梯度问题与解决方案"""
    x, W1_base, _, W2_base, _, W3_base, _, y = build_example_network()

    def run_once(title, x_in, W1_init, W2_init, W3_init, act='relu'):
        W1 = W1_init.clone().detach().requires_grad_(True)
        W2 = W2_init.clone().detach().requires_grad_(True)
        W3 = W3_init.clone().detach().requires_grad_(True)
        fn = torch.relu if act == 'relu' else torch.sigmoid
        o = fn(fn(x_in @ W1) @ W2) @ W3
        L = 0.5 * ((o - y) ** 2).sum()
        L.backward()
        print(
            f'{title:26s} | '
            f'|W1.grad|均值={W1.grad.abs().mean():.6f} | '
            f'|W3.grad|均值={W3.grad.abs().mean():.6f}'
        )

    print('\n================ 四、四大梯度问题与解决方案对比 ================')
    # 问题1：激活函数 ReLU vs Sigmoid
    run_once('1A. ReLU (推荐)', x, W1_base, W2_base, W3_base, act='relu')
    run_once('1B. Sigmoid (易梯度消失)', x, W1_base, W2_base, W3_base, act='sigmoid')

    # 问题2：权重初始化太小 vs 太大 vs Xavier
    torch.manual_seed(0)
    x_norm = torch.randn(1, 10)  # 标准正态分布输入
    W1_s, W2_s, W3_s = torch.randn(10, 6) * 0.05, torch.randn(6, 3) * 0.05, torch.randn(3, 2) * 0.05
    run_once('2A. 权重太小 (std=0.05)', x_norm, W1_s, W2_s, W3_s, act='relu')

    torch.manual_seed(0)
    W1_b, W2_b, W3_b = torch.randn(10, 6) * 5.0, torch.randn(6, 3) * 5.0, torch.randn(3, 2) * 5.0
    run_once('2B. 权重太大 (std=5.0)', x_norm, W1_b, W2_b, W3_b, act='relu')

    torch.manual_seed(0)
    # Xavier 初始化：std = sqrt(2 / (n_in + n_out))
    W1_x = torch.randn(10, 6) * (2.0 / (10 + 6)) ** 0.5
    W2_x = torch.randn(6, 3) * (2.0 / (6 + 3)) ** 0.5
    W3_x = torch.randn(3, 2) * (2.0 / (3 + 2)) ** 0.5
    run_once('2C. Xavier初始化 (推荐)', x_norm, W1_x, W2_x, W3_x, act='relu')

    # 问题3：输入特征量级悬殊（未标准化）
    x_unnorm = torch.tensor([[2020.0, 2.0, -1.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    W1_c = W1_base.clone().detach().requires_grad_(True)
    W2_c = W2_base.clone().detach().requires_grad_(True)
    W3_c = W3_base.clone().detach().requires_grad_(True)
    o_c = torch.relu(torch.relu(x_unnorm @ W1_c) @ W2_c) @ W3_c
    L_c = 0.5 * ((o_c - y) ** 2).sum()
    L_c.backward()
    ratio = abs(W1_c.grad[0, 0].item() / W1_c.grad[1, 0].item())
    print(
        f'3. 未标准化(x1=2020,x2=2)  | '
        f'W1第1行梯度={W1_c.grad[0, 0]:.2f} vs 第2行梯度={W1_c.grad[1, 0]:.2f} '
        f'(相差 {ratio:.1f} 倍!)'
    )

    # 问题4：损失函数选择（极度猜错时，Sigmoid+MSE vs Softmax+CrossEntropy）
    o_wrong = torch.tensor([[-5.0, 5.0]], requires_grad=True)  # 真实是第0类，模型却极度自信猜第1类
    p_wrong = torch.sigmoid(o_wrong)
    L_smse = 0.5 * ((p_wrong - y) ** 2).sum()
    L_smse.backward()
    g_smse = o_wrong.grad.clone()

    o_wrong.grad.zero_()
    L_ce = torch.nn.functional.cross_entropy(o_wrong, torch.tensor([0]))
    L_ce.backward()
    g_ce = o_wrong.grad.clone()
    print(f'4A. 极度猜错 Sigmoid+MSE 出口梯度 dL/do = {g_smse.numpy().round(6)} (几乎没惩罚!)')
    print(f'4B. 极度猜错 CrossEntropy 出口梯度 dL/do = {g_ce.numpy().round(6)} (满格纠偏!)')


if __name__ == '__main__':
    verify_manual_backprop()
    compare_four_problems()

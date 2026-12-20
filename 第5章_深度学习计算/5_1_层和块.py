# 5.1 层和块 —— 纯 PyTorch 核心实验版
# 不依赖 d2l、不画图，用 5 个直击本质的小实验演示：
# 1) 回顾 nn.Sequential 与自定义块 MLP（继承 nn.Module）
# 2) 手写 MySequential 拆解底层 _modules，并实测“用普通 Python list 存层”会丢参数（练习1）
# 3) FixedHiddenMLP：常数参数、层复用（参数共享）、while 动态控制流 + 极简数字版验证反向传播
# 4) 嵌套组合块 NestMLP 与 chimera（嵌合体）
# 5) 课后练习 2（平行块 ParallelBlock）与 练习 3（块工厂函数 vs 误共享同一个实例）

import torch
from torch import nn
from torch.nn import functional as F


# ==================== 实验 1：nn.Sequential 与自定义块 MLP ====================
class MLP(nn.Module):
    def __init__(self):
        # 必须调用父类 nn.Module 的构造函数，初始化 _modules/_parameters/_buffers 等内部登记簿
        super().__init__()
        self.hidden = nn.Linear(20, 256)  # 隐藏层：输入 20 维 -> 输出 256 维
        self.out = nn.Linear(256, 10)     # 输出层：输入 256 维 -> 输出 10 维

    def forward(self, X):
        # 使用函数式接口 F.relu（无状态、无参数）
        return self.out(F.relu(self.hidden(X)))


def demo_basic_mlp():
    print('================ 实验 1：nn.Sequential 与自定义块 MLP ================')
    torch.manual_seed(42)
    X = torch.rand(2, 20)  # 2 个样本，每个样本 20 个特征

    # 1A. 官方顺序块 nn.Sequential
    seq_net = nn.Sequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10))
    Y_seq = seq_net(X)  # 等价于 seq_net.__call__(X)，内部自动触发 hooks 后再调 forward
    print(f'nn.Sequential 输入形状: {tuple(X.shape)} -> 输出形状: {tuple(Y_seq.shape)}')

    # 1B. 自定义块 MLP
    mlp_net = MLP()
    Y_mlp = mlp_net(X)
    print(f'自定义 MLP    输入形状: {tuple(X.shape)} -> 输出形状: {tuple(Y_mlp.shape)}')
    print('MLP 自动收集到的参数名与形状:')
    for name, param in mlp_net.named_parameters():
        print(f'  {name:15s} -> {tuple(param.shape)}')
    print()


# ==================== 实验 2：手写 MySequential 与“Python list 丢参数”踩坑对比 ====================
class MySequential(nn.Module):
    def __init__(self, *args):
        super().__init__()
        for idx, module in enumerate(args):
            # 注册到父类维护的有序字典 _modules 中，PyTorch 才能自动管理子块参数
            self._modules[str(idx)] = module

    def forward(self, X):
        # OrderedDict 保证严格按插入顺序遍历
        for block in self._modules.values():
            X = block(X)
        return X


class BadListSequential(nn.Module):
    """错误示范（对应练习1）：把子层塞进普通 Python list"""
    def __init__(self, *args):
        super().__init__()
        self.layers = list(args)  # PyTorch 看不到普通 list 里面的层！

    def forward(self, X):
        for block in self.layers:
            X = block(X)
        return X


class GoodModuleListSequential(nn.Module):
    """工程正确写法：若确实想用列表风格，使用 nn.ModuleList"""
    def __init__(self, *args):
        super().__init__()
        self.layers = nn.ModuleList(args)

    def forward(self, X):
        for block in self.layers:
            X = block(X)
        return X


def demo_my_sequential_and_pitfall():
    print('================ 实验 2：MySequential 与普通 list 丢参数对比 ================')
    torch.manual_seed(42)
    X = torch.rand(2, 20)

    good_seq = MySequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10))
    bad_list = BadListSequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10))
    good_mlist = GoodModuleListSequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 10))

    print(f'MySequential (_modules)       前向输出形状: {tuple(good_seq(X).shape)} | 可见参数张量个数: {len(list(good_seq.parameters()))}')
    print(f'BadListSequential (普通 list) 前向输出形状: {tuple(bad_list(X).shape)} | 可见参数张量个数: {len(list(bad_list.parameters()))}  <-- 0 个！优化器根本训练不了！')
    print(f'GoodModuleList (ModuleList)   前向输出形状: {tuple(good_mlist(X).shape)} | 可见参数张量个数: {len(list(good_mlist.parameters()))}')
    print()


# ==================== 实验 3：FixedHiddenMLP（常数参数、参数共享、while 控制流） ====================
class FixedHiddenMLP(nn.Module):
    def __init__(self):
        super().__init__()
        # 课本写法：不计算梯度的随机常量权重（注意：工程上更推荐用 register_buffer，以便 .to(device) 自动同步设备）
        self.register_buffer('rand_weight', torch.rand((20, 20)))
        self.linear = nn.Linear(20, 20)

    def forward(self, X):
        X = self.linear(X)
        # 使用常量参数 rand_weight + 矩阵乘法 torch.mm + ReLU
        X = F.relu(torch.mm(X, self.rand_weight) + 1)
        # 复用同一个全连接层 self.linear -> 参数共享
        X = self.linear(X)
        # Python 动态控制流：只要 L1 范数（绝对值之和）> 1，就不断除以 2
        while X.abs().sum() > 1:
            X = X / 2  # 用非原地除法 X = X / 2，比原地 X /= 2 对自动微分更安全
        return X.sum()


class TinyControlFlowDemo(nn.Module):
    """极简 2 维数字手算验证版：演示常数参数 + 层复用 + while 循环的数值与梯度"""
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            # 手工设权重矩阵 W = [[1, 0], [0, 1]]（单位阵，方便手算）
            self.linear.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        # 固定常数矩阵 C = [[1, 1], [0, 2]]（不需要梯度）
        self.register_buffer('C', torch.tensor([[1.0, 1.0], [0.0, 2.0]]))

    def forward(self, X):
        h1 = self.linear(X)                  # 第 1 次过 linear
        h2 = F.relu(torch.mm(h1, self.C) + 1)  # 乘固定常量 C 再加 1 过 ReLU
        h3 = self.linear(h2)                 # 第 2 次复用同一个 linear！
        steps = 0
        out = h3
        while out.abs().sum() > 1:
            out = out / 2
            steps += 1
        return out.sum(), steps, h1, h2, h3


def demo_fixed_hidden_and_hand_calc():
    print('================ 实验 3：FixedHiddenMLP 与极简数字手算验证 ================')
    torch.manual_seed(42)
    X = torch.rand(2, 20)
    fixed_net = FixedHiddenMLP()
    Y = fixed_net(X)
    print(f'课本 FixedHiddenMLP 输出标量: {Y.item():.4f}, grad_fn={Y.grad_fn}')
    print(f'可见可学习参数（不含常量 rand_weight）: {[n for n, _ in fixed_net.named_parameters()]}')
    print(f'已注册缓冲区（常量张量，会随模型迁移设备）: {[n for n, _ in fixed_net.named_buffers()]}')

    # 极简数字手算核对
    tiny = TinyControlFlowDemo()
    x_tiny = torch.tensor([[1.0, 2.0]])  # 1 个样本，特征 [1, 2]
    y_tiny, steps, h1, h2, h3 = tiny(x_tiny)
    y_tiny.backward()  # 验证动态 while 循环 + 共享层的反向传播完全自动完成！
    print('\n--- 极简数字手算核对（输入 x = [[1, 2]]） ---')
    print(f'步骤 1: h1 = linear(x)        = {h1.tolist()}')
    print(f'步骤 2: h2 = ReLU(h1 @ C + 1) = {h2.tolist()}')
    print(f'步骤 3: h3 = linear(h2)       = {h3.tolist()} (L1范数 = {h3.abs().sum().item():.1f})')
    print(f'步骤 4: while 循环除以 2 次数 = {steps} 次 (缩小 2^{steps} = {2**steps} 倍)')
    print(f'步骤 5: 最终输出标量 y        = {y_tiny.item():.6f} (手算应为 8 / 8 = 1.0)')
    print(f'自动求导得到的共享层 W 梯度（两次复用梯度自动相加）:\n{tiny.linear.weight.grad}')
    print()


# ==================== 实验 4：嵌套组合块 NestMLP 与 chimera ====================
class NestMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(20, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU()
        )
        self.linear = nn.Linear(32, 16)

    def forward(self, X):
        return self.linear(self.net(X))


def demo_nested_blocks():
    print('================ 实验 4：嵌套组合块 NestMLP + chimera ================')
    torch.manual_seed(42)
    X = torch.rand(2, 20)
    # 嵌合体：自定义嵌套块(20->16) -> 线性层(16->20) -> 带控制流的块(20->标量)
    chimera = nn.Sequential(NestMLP(), nn.Linear(16, 20), FixedHiddenMLP())
    out = chimera(X)
    print(f'chimera 输入形状: {tuple(X.shape)} -> 最终标量输出: {out.item():.4f}')
    print('chimera 内部层级结构:')
    print(chimera)
    print()


# ==================== 实验 5：课后练习 2（平行块）与 练习 3（块工厂函数） ====================
class ParallelBlock(nn.Module):
    """练习 2：平行块，输入 X 同时喂给 net1 和 net2，在特征维（dim=1）拼接输出"""
    def __init__(self, net1, net2):
        super().__init__()
        self.net1 = net1
        self.net2 = net2

    def forward(self, X):
        # dim=1 表示按列拼接（保持 batch 样本数不变，把两个分支的输出特征拼宽）
        return torch.cat((self.net1(X), self.net2(X)), dim=1)


def make_repeated_network(block_cls, num_blocks, *args, **kwargs):
    """练习 3：块工厂函数，每次循环都新建一个独立实例，而非复用同一个实例"""
    return nn.Sequential(*[block_cls(*args, **kwargs) for _ in range(num_blocks)])


def demo_exercises():
    print('================ 实验 5：练习 2（平行块）与 练习 3（块工厂） ================')
    torch.manual_seed(42)
    X = torch.rand(2, 20)

    # 练习 2：平行块 (2,20) -> 分支1(2,8) 和 分支2(2,12) -> 拼接成 (2,20)
    pblock = ParallelBlock(nn.Linear(20, 8), nn.Linear(20, 12))
    Y_p = pblock(X)
    print(f'练习 2 ParallelBlock: 输入 {tuple(X.shape)} -> 拼接输出 {tuple(Y_p.shape)}')

    # 练习 3：工厂函数生成 3 个独立的 MLP（20->20）串联
    def make_small_block():
        return nn.Sequential(nn.Linear(20, 20), nn.ReLU())

    big_net = make_repeated_network(make_small_block, num_blocks=3)
    Y_big = big_net(X)
    # 验证第 0 个块和第 1 个块是不是不同对象（权重不共享）
    is_same_obj = (big_net[0][0].weight is big_net[1][0].weight)
    print(f'练习 3 块工厂串联 3 个独立块: 输出形状 {tuple(Y_big.shape)} | 第0块与第1块是否共享同一权重: {is_same_obj}')


if __name__ == '__main__':
    demo_basic_mlp()
    demo_my_sequential_and_pitfall()
    demo_fixed_hidden_and_hand_calc()
    demo_nested_blocks()
    demo_exercises()

# 6.6 卷积神经网络（LeNet） —— 纯 PyTorch 核心实验版
# 不依赖 d2l、不画图，用 3 个直击本质的实验演示：
# 1) 搭建经典 LeNet-5，逐层打印输出形状（对照课本图 6.6.1 & 图 6.6.2）并统计各层参数量占比
# 2) 在 Fashion-MNIST 上实训经典 LeNet（Sigmoid + AvgPool2d + Xavier 初始化 + SGD lr=0.9）
# 3) 课后拓展对比：现代改良版 LeNet（仅把 Sigmoid->ReLU、AvgPool2d->MaxPool2d），直观对比收敛速度与测试准确率

import os
import time
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets


# ==================== 构造经典 LeNet 与现代改良版 LeNet ====================
def build_lenet_classic():
    """经典 LeNet-5（去掉最后一层高斯激活，其余与 1998 年原版一致）"""
    return nn.Sequential(
        # --- 第一部分：卷积编码器（提取空间特征，缩小高宽、增加通道） ---
        nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2), nn.Sigmoid(),
        nn.AvgPool2d(kernel_size=2, stride=2),
        nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5), nn.Sigmoid(),
        nn.AvgPool2d(kernel_size=2, stride=2),
        # --- 展平过渡层：保留批量维 N，把 (16, 5, 5) 拉平成长度 400 的一维向量 ---
        nn.Flatten(),
        # --- 第二部分：全连接层密集块（把提取出的高级特征映射到 10 个类别打分） ---
        nn.Linear(in_features=16 * 5 * 5, out_features=120), nn.Sigmoid(),
        nn.Linear(in_features=120, out_features=84), nn.Sigmoid(),
        nn.Linear(in_features=84, out_features=10)
    )


def build_lenet_modern():
    """现代改良版 LeNet：将 Sigmoid 换为 ReLU，将 AvgPool2d 换为 MaxPool2d"""
    return nn.Sequential(
        nn.Conv2d(1, 6, kernel_size=5, padding=2), nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(6, 16, kernel_size=5), nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Flatten(),
        nn.Linear(16 * 5 * 5, 120), nn.ReLU(),
        nn.Linear(120, 84), nn.ReLU(),
        nn.Linear(84, 10)
    )


# ==================== 实验 1：逐层形状追踪 & 参数量结构拆解 ====================
def demo_shape_and_params(net):
    print('================ 实验 1：LeNet 逐层形状追踪 & 参数量统计 ================')
    X = torch.rand(size=(1, 1, 28, 28), dtype=torch.float32)
    conv_params = 0
    fc_params = 0
    for idx, layer in enumerate(net):
        X = layer(X)
        n_params = sum(p.numel() for p in layer.parameters())
        if isinstance(layer, nn.Conv2d):
            conv_params += n_params
        elif isinstance(layer, nn.Linear):
            fc_params += n_params
        print(f'  [{idx:2d}] {layer.__class__.__name__:10s} -> 输出形状: {str(tuple(X.shape)):18s} | 本层参数量: {n_params:,}')

    total_params = conv_params + fc_params
    print(f'\n参数量结构汇总：总计 {total_params:,} 个参数')
    print(f'  卷积编码器（Conv1 + Conv2）: {conv_params:,} ({conv_params / total_params * 100:.1f}%)')
    print(f'  全连接块  （FC1+FC2+FC3）  : {fc_params:,} ({fc_params / total_params * 100:.1f}%)  <-- 绝大多数参数集中在全连接层！\n')


# ==================== 数据加载（直接复用第 3 章已下载的 Fashion-MNIST） ====================
def load_fashion_mnist(batch_size=256):
    # 优先复用 E:\深度学习\第3章_线性神经网络\data 下已下载的数据集，避免重复下载
    existing_dir = r'E:\深度学习\第3章_线性神经网络\data'
    data_dir = existing_dir if os.path.exists(existing_dir) else './data'
    train_raw = datasets.FashionMNIST(root=data_dir, train=True, download=True)
    test_raw = datasets.FashionMNIST(root=data_dir, train=False, download=True)

    # 一次性将 uint8 像素 [0, 255] 转为 float32 [0.0, 1.0] 并补出通道维 (N, 1, 28, 28)
    # 相比每轮 DataLoader 逐张做 PIL->Tensor 转换，纯 CPU 上训练可提速 5~10 倍！
    X_train = train_raw.data.float().unsqueeze(1) / 255.0
    y_train = train_raw.targets
    X_test = test_raw.data.float().unsqueeze(1) / 255.0
    y_test = test_raw.targets

    train_iter = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    test_iter = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)
    return train_iter, test_iter


# ==================== 通用评估与训练函数 ====================
def evaluate_accuracy(net, data_iter, device):
    """在指定设备（CPU/GPU）上计算模型在数据集上的分类准确率"""
    net.eval()  # 切换为评估模式
    correct, total = 0, 0
    with torch.no_grad():  # 评估阶段关闭梯度计算，省内存且提速
        for X, y in data_iter:
            X, y = X.to(device), y.to(device)
            preds = net(X).argmax(dim=1)  # 沿类别维取最大得分对应的类别下标
            correct += (preds == y).sum().item()
            total += y.numel()
    return correct / total


def train_model(net, train_iter, test_iter, num_epochs, lr, device, title, init_mode='xavier'):
    print(f'================ {title} ================')

    def init_weights(m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            if init_mode == 'xavier':
                nn.init.xavier_uniform_(m.weight)   # 适合 Sigmoid/Tanh 的 Xavier 均匀初始化
            else:
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')  # 适合 ReLU 的 He/Kaiming 初始化

    torch.manual_seed(42)
    net.apply(init_weights)
    net.to(device)

    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()  # 内置 LogSoftmax + NLLLoss，直接接收原始 logits

    t0 = time.time()
    for epoch in range(1, num_epochs + 1):
        net.train()  # 切换为训练模式
        loss_sum, correct, total = 0.0, 0, 0
        for X, y in train_iter:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()          # 1. 清空梯度
            y_hat = net(X)                 # 2. 前向传播得到 logits
            loss = loss_fn(y_hat, y)       # 3. 计算交叉熵损失
            loss.backward()                # 4. 反向传播算梯度
            optimizer.step()               # 5. 更新参数

            with torch.no_grad():
                loss_sum += loss.item() * y.numel()
                correct += (y_hat.argmax(dim=1) == y).sum().item()
                total += y.numel()

        train_loss = loss_sum / total
        train_acc = correct / total
        test_acc = evaluate_accuracy(net, test_iter, device)
        if epoch in (1, 2, 5, 8, num_epochs):
            print(f'  epoch {epoch:2d}/{num_epochs} | train_loss: {train_loss:.4f} | train_acc: {train_acc*100:5.2f}% | test_acc: {test_acc*100:5.2f}%')

    elapsed = time.time() - t0
    print(f'  训练完成（设备: {device}，耗时: {elapsed:.1f}s，最终测试集准确率: {test_acc*100:.2f}%）\n')


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 实验 1：逐层形状与参数量拆解
    classic_net = build_lenet_classic()
    demo_shape_and_params(classic_net)

    # 加载 Fashion-MNIST 数据集
    train_iter, test_iter = load_fashion_mnist(batch_size=256)

    # 实验 2：经典 LeNet（教材原配置：Sigmoid + AvgPool2d + Xavier + SGD lr=0.9）
    train_model(
        classic_net, train_iter, test_iter,
        num_epochs=10, lr=0.9, device=device,
        title='实验 2：经典 LeNet（Sigmoid + AvgPool2d, lr=0.9）在 Fashion-MNIST 上训练',
        init_mode='xavier'
    )

    # 实验 3：现代改良版 LeNet（仅换 ReLU + MaxPool2d + Kaiming + SGD lr=0.1）
    modern_net = build_lenet_modern()
    train_model(
        modern_net, train_iter, test_iter,
        num_epochs=10, lr=0.1, device=device,
        title='实验 3：现代改良 LeNet（ReLU + MaxPool2d, lr=0.1）对比实验',
        init_mode='kaiming'
    )

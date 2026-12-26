# 7.1 深度卷积神经网络（AlexNet） —— 100% 复现书本 7.1 架构与训练流程（纯原生 PyTorch）
# 对照课本：
#   - 图 7.1.2（ImageNet 原版架构）：输入 (1, 3, 224, 224) -> 输出 (1, 1000)，总参数 50,844,008
#   - 7.1.2 ~ 7.1.4 教材代码（Fashion-MNIST 版）：输入 (1, 1, 224, 224) -> 输出 (1, 10)，总参数 46,764,746
#   - 训练超参数严格对齐教材：batch_size=128, resize=224, lr=0.01, num_epochs=10, Xavier 初始化 + SGD
#   - 云端 GPU（魔搭 / Kaggle / Colab）直接运行即自动跑满 10 轮；本地纯 CPU 默认只做架构验证与单步冒烟测试

import os
import time
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets


# ==================== 7.1.2 复现书本 AlexNet 网络架构 ====================
def build_alexnet(in_channels=1, num_classes=10):
    """
    严格复现课本 7.1.2 节 AlexNet 架构（8 层含参网络：5 个卷积层 + 3 个全连接层）
    参数：
      in_channels: 输入通道数（图 7.1.2 ImageNet 为 3；教材 Fashion-MNIST 为 1）
      num_classes: 输出类别数（图 7.1.2 ImageNet 为 1000；教材 Fashion-MNIST 为 10）
    """
    return nn.Sequential(
        # 第 1 卷积层：11×11 大卷积核 + 步幅 4 + 填充 1，快速捕捉大尺度特征并缩小高宽（224 -> 54）
        nn.Conv2d(in_channels, 96, kernel_size=11, stride=4, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2),  # 54 -> 26（3×3 重叠最大汇聚）

        # 第 2 卷积层：5×5 卷积核 + 填充 2 保持高宽不变（26 -> 26），通道扩至 256
        nn.Conv2d(96, 256, kernel_size=5, padding=2),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2),  # 26 -> 12

        # 第 3、4、5 卷积层：连续三个 3×3 卷积（填充 1 保持 12×12 不变），前两层后不接汇聚层
        nn.Conv2d(256, 384, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(384, 384, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(384, 256, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2),  # 12 -> 5

        # 展平层：保留批量维 N，把 (256, 5, 5) 拉平为 256 * 5 * 5 = 6400 维向量
        nn.Flatten(),

        # 两个 4096 维全连接隐藏层，各配 Dropout(p=0.5) 防止过拟合
        nn.Linear(6400, 4096),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(4096, 4096),
        nn.ReLU(),
        nn.Dropout(p=0.5),

        # 输出层：输出各类别原始打分 logits（ImageNet 为 1000 类，Fashion-MNIST 为 10 类）
        nn.Linear(4096, num_classes)
    )


# ==================== 逐层形状 & 参数量检验（对照课本第 253 页） ====================
def inspect_alexnet(net, input_shape, title):
    print(f'================ {title} ================')
    X = torch.randn(*input_shape)
    conv_params, fc_params = 0, 0
    for idx, layer in enumerate(net):
        X = layer(X)
        n_params = sum(p.numel() for p in layer.parameters())
        if isinstance(layer, nn.Conv2d):
            conv_params += n_params
        elif isinstance(layer, nn.Linear):
            fc_params += n_params
        print(f'  [{idx:2d}] {layer.__class__.__name__:10s} output shape: {str(tuple(X.shape)):18s} | 参数量: {n_params:10,d}')
    total = conv_params + fc_params
    print(f'  汇总：总参数量 = {total:,}（卷积层 {conv_params:,} [{conv_params/total*100:.2f}%] | 全连接层 {fc_params:,} [{fc_params/total*100:.2f}%]）\n')


# ==================== 7.1.3 读取 Fashion-MNIST 数据集 ====================
def load_fashion_mnist(batch_size=128):
    """
    优先复用本地已下载的 Fashion-MNIST；若上传到云端 Linux GPU 环境则自动下载到 ./data
    """
    candidate_dirs = [
        r'E:\深度学习\AlexNet实现\data',
        r'E:\深度学习\第3章_线性神经网络\data',
    ]
    data_dir = next((d for d in candidate_dirs if os.path.exists(d)), './data')
    train_raw = datasets.FashionMNIST(root=data_dir, train=True, download=True)
    test_raw = datasets.FashionMNIST(root=data_dir, train=False, download=True)

    # 一次性转为 float32 [0.0, 1.0] 并补出通道维 (N, 1, 28, 28)
    X_train = train_raw.data.float().unsqueeze(1) / 255.0
    y_train = train_raw.targets
    X_test = test_raw.data.float().unsqueeze(1) / 255.0
    y_test = test_raw.targets

    train_iter = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    test_iter = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)
    return train_iter, test_iter


# ==================== 7.1.4 训练与评估（严格对齐教材 d2l.train_ch6） ====================
def evaluate_accuracy(net, data_iter, device, resize=224):
    net.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X, y in data_iter:
            X, y = X.to(device), y.to(device)
            if resize is not None:
                # 将 28×28 双线性插值上采样至 224×224（等价于教材 load_data_fashion_mnist(..., resize=224)）
                X = F.interpolate(X, size=(resize, resize), mode='bilinear', align_corners=False)
            preds = net(X).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.numel()
    return correct / total


def train_alexnet(net, train_iter, test_iter, num_epochs, lr, device, resize=224):
    # 与教材 d2l.train_ch6 保持一致：卷积层和全连接层使用 Xavier 均匀初始化
    def init_weights(m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    torch.manual_seed(42)
    net.apply(init_weights)
    net.to(device)
    print(f'================ 7.1.4 开始训练书本版 AlexNet（设备: {device}） ================')

    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.time()
    test_acc = 0.0
    for epoch in range(1, num_epochs + 1):
        net.train()
        loss_sum, correct, total = 0.0, 0, 0
        for X, y in train_iter:
            X, y = X.to(device), y.to(device)
            if resize is not None:
                X = F.interpolate(X, size=(resize, resize), mode='bilinear', align_corners=False)

            optimizer.zero_grad()
            y_hat = net(X)
            loss = loss_fn(y_hat, y)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                loss_sum += loss.item() * y.numel()
                correct += (y_hat.argmax(dim=1) == y).sum().item()
                total += y.numel()

        train_loss = loss_sum / total
        train_acc = correct / total
        test_acc = evaluate_accuracy(net, test_iter, device, resize=resize)
        print(f'  epoch {epoch:2d}/{num_epochs} | train_loss: {train_loss:.4f} | train_acc: {train_acc*100:5.2f}% | test_acc: {test_acc*100:5.2f}%')

    elapsed = time.time() - t0
    print(f'  训练完成！总耗时: {elapsed:.1f}s | 最终测试集准确率: {test_acc*100:.2f}%')

    # 保存训练好的模型权重
    save_path = 'alexnet_fashion_mnist.pth'
    torch.save(net.state_dict(), save_path)
    print(f'  模型权重已保存至: {os.path.abspath(save_path)}')


if __name__ == '__main__':
    # 1. 复现课本图 7.1.2 架构检验（ImageNet：3 × 224 × 224 -> 1000 类）
    net_imagenet = build_alexnet(in_channels=3, num_classes=1000)
    inspect_alexnet(net_imagenet, (1, 3, 224, 224), '复现检验 A：课本图 7.1.2（3×224×224 -> 1000 类）')

    # 2. 复现课本 7.1.2 节代码架构检验（Fashion-MNIST：1 × 224 × 224 -> 10 类）
    net = build_alexnet(in_channels=1, num_classes=10)
    inspect_alexnet(net, (1, 1, 224, 224), '复现检验 B：课本 7.1.2 代码（1×224×224 -> 10 类）')

    # 3. 加载教材 7.1.3 数据集（batch_size=128）
    batch_size, lr, num_epochs = 128, 0.01, 10
    train_iter, test_iter = load_fashion_mnist(batch_size=batch_size)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 开关：若想强制在本地纯 CPU 上跑完整 10 轮（约 4.5 小时），可改为 True
    FORCE_CPU_FULL_TRAIN = False

    if device.type == 'cuda' or FORCE_CPU_FULL_TRAIN:
        # 检测到云端/本地 GPU（或用户显式开启强制 CPU 训练），直接跑完整教材 10 轮
        train_alexnet(net, train_iter, test_iter, num_epochs=num_epochs, lr=lr, device=device, resize=224)
    else:
        # 本地纯 CPU：执行 1 个小批次前向+反向冒烟自检，验证整条训练代码 100% 无 Bug 且不卡机
        print('================ 本地纯 CPU 冒烟自检（1 个 8 张图小批次） ================')
        X_sample, y_sample = next(iter(train_iter))
        X_sample = F.interpolate(X_sample[:8], size=(224, 224), mode='bilinear', align_corners=False)
        y_sample = y_sample[:8]
        opt = torch.optim.SGD(net.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()
        opt.zero_grad()
        y_hat = net(X_sample)
        loss = loss_fn(y_hat, y_sample)
        loss.backward()
        opt.step()
        print(f'  前向输出形状: {tuple(y_hat.shape)} | 单步损失值: {loss.item():.4f} | 反向传播与更新通过！')
        print('  提示：直接把本脚本上传到免费云端 GPU（魔搭 / Kaggle / Colab），运行即自动执行完整 10 轮训练。')

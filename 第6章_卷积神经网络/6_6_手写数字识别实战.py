# 6.6 实战项目：基于 LeNet 的手写数字识别完整程序（纯 PyTorch 版）
# 功能闭环：
#   1) 自动加载/下载 MNIST 手写数字数据集（60,000 训练 + 10,000 测试）
#   2) 用 nn.Module 子类亲手搭建现代改良版 LeNet（ReLU + MaxPool2d）
#   3) 训练 5 轮并把学到的权重保存为 lenet_mnist.pth（下次运行直接加载，无需重训）
#   4) 专业级 5 步图像预处理管线：支持识别你自己用“画图”软件手画的白底黑字 PNG/JPG 图片！
#
# 命令行用法：
#   - 首次训练并运行内置自测：python 6_6_手写数字识别实战.py
#   - 识别你自己的手写数字图片：python 6_6_手写数字识别实战.py 你的数字图片.png
#   - 强制重新训练模型        ：python 6_6_手写数字识别实战.py --retrain

import os
import sys
import time
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets
from PIL import Image, ImageDraw

# 统一把数据、权重和测试图片放在本脚本所在目录下，避免路径混乱
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_PATH = os.path.join(BASE_DIR, 'lenet_mnist.pth')


# ==================== 模块 1：搭建自己的 LeNet 网络（继承 nn.Module） ====================
class MyLeNet(nn.Module):
    """现代改良版 LeNet：结构与 6.6 课本完全一致，仅将 Sigmoid->ReLU、AvgPool2d->MaxPool2d"""
    def __init__(self):
        super().__init__()  # 必须调用父类构造函数，初始化参数登记簿
        # --- 卷积编码器（提取局部空间特征：28x28 -> 14x14 -> 10x10 -> 5x5） ---
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- 全连接分类器（16*5*5=400 -> 120 -> 84 -> 10） ---
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(in_features=16 * 5 * 5, out_features=120)
        self.fc2 = nn.Linear(in_features=120, out_features=84)
        self.fc3 = nn.Linear(in_features=84, out_features=10)

    def forward(self, x):
        # x 输入形状: (N, 1, 28, 28)
        x = self.pool1(F.relu(self.conv1(x)))  # -> (N, 6, 28, 28) -> (N, 6, 14, 14)
        x = self.pool2(F.relu(self.conv2(x)))  # -> (N, 16, 10, 10) -> (N, 16, 5, 5)
        x = self.flatten(x)                    # -> (N, 400)
        x = F.relu(self.fc1(x))                # -> (N, 120)
        x = F.relu(self.fc2(x))                # -> (N, 84)
        logits = self.fc3(x)                   # -> (N, 10) 未归一化原始打分（logits）
        return logits


# ==================== 模块 2：加载 MNIST 手写数字数据集 ====================
def load_mnist_data(batch_size=256):
    train_raw = datasets.MNIST(root=DATA_DIR, train=True, download=True)
    test_raw = datasets.MNIST(root=DATA_DIR, train=False, download=True)

    # 一次性转为 float32，范围缩放到 [0.0, 1.0]，补出通道维 -> (N, 1, 28, 28)
    X_train = train_raw.data.float().unsqueeze(1) / 255.0
    y_train = train_raw.targets
    X_test = test_raw.data.float().unsqueeze(1) / 255.0
    y_test = test_raw.targets

    print(f'[数据就绪] 训练集: {tuple(X_train.shape)}, 测试集: {tuple(X_test.shape)}, 像素范围: [{X_train.min():.1f}, {X_train.max():.1f}]')
    train_iter = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    test_iter = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)
    return train_iter, test_iter


# ==================== 模块 3：训练与测试评估，并保存权重文件 ====================
def evaluate_accuracy(model, data_iter, device):
    model.eval()  # 评估模式
    correct, total = 0, 0
    with torch.no_grad():  # 关闭梯度计算，省内存提速
        for X, y in data_iter:
            X, y = X.to(device), y.to(device)
            preds = model(X).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.numel()
    return correct / total


def train_and_save(device, num_epochs=5, lr=1e-3, batch_size=256):
    print('================ 开始训练 MyLeNet（MNIST 手写数字识别） ================')
    torch.manual_seed(42)
    train_iter, test_iter = load_mnist_data(batch_size=batch_size)

    model = MyLeNet().to(device)
    # 针对 ReLU 使用 Kaiming（何恺明）初始化
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
            nn.init.zeros_(m.bias)

    # Adam（自适应矩估计优化器）在手写数字任务上收敛极快且无需反复调学习率
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()  # 交叉熵损失函数（内部自带 Softmax）

    t0 = time.time()
    for epoch in range(1, num_epochs + 1):
        model.train()  # 训练模式
        loss_sum, correct, total = 0.0, 0, 0
        for X, y in train_iter:
            X, y = X.to(device), y.to(device)
            # --- 深度学习训练黄金 5 步 ---
            optimizer.zero_grad()          # 1. 清空上一批梯度
            logits = model(X)              # 2. 前向传播算 10 类打分
            loss = loss_fn(logits, y)      # 3. 算交叉熵损失
            loss.backward()                # 4. 反向传播算梯度
            optimizer.step()               # 5. 按梯度更新参数

            with torch.no_grad():
                loss_sum += loss.item() * y.numel()
                correct += (logits.argmax(dim=1) == y).sum().item()
                total += y.numel()

        train_loss = loss_sum / total
        train_acc = correct / total
        test_acc = evaluate_accuracy(model, test_iter, device)
        print(f'  epoch {epoch}/{num_epochs} | train_loss: {train_loss:.4f} | train_acc: {train_acc*100:5.2f}% | test_acc: {test_acc*100:5.2f}%')

    # 只保存参数字典 state_dict（PyTorch 官方最佳实践，轻量且跨版本安全）
    torch.save(model.state_dict(), MODEL_PATH)
    print(f'[训练完成] 设备: {device}，耗时: {time.time() - t0:.1f}s，权重已保存到: {MODEL_PATH}\n')
    return model


# ==================== 模块 4：识别自己手画数字的专业级 5 步预处理管线 ====================
def preprocess_handwritten_image(img_path):
    """
    将任意尺寸、任意底色（白底黑字或黑底白字）的手写数字图片，
    严格对齐成与 MNIST 训练分布一致的 (1, 1, 28, 28) 浮点张量！
    """
    # 第 1 步：打开图片并转为单通道灰度图（'L' = Luminance 亮度模式，值域 0~255）
    img = Image.open(img_path).convert('L')
    arr = torch.tensor(bytearray(img.tobytes()), dtype=torch.float32).reshape(img.height, img.width)

    # 第 2 步：自动检测“白底黑字”并反色为 MNIST 要求的“黑底白字”
    # 原理：图片背景通常占大多数面积，若平均亮度 > 127，说明是白底黑字，用 255 - 像素 反色！
    if arr.mean().item() > 127.0:
        arr = 255.0 - arr

    # 第 3 步：抑制微弱灰底噪点（把低于 30 的背景杂色归零，避免照片阴影干扰）
    arr = torch.where(arr < 30.0, torch.zeros_like(arr), arr)

    # 寻找笔画所在的最紧致外接矩形（Bounding Box），裁掉大片无用黑边
    nonzero = torch.nonzero(arr > 0)
    if nonzero.numel() == 0:
        raise ValueError('图片中未检测到任何手写笔画（全为空白），请检查图片内容！')
    y_min, x_min = nonzero.min(dim=0).values.tolist()
    y_max, x_max = nonzero.max(dim=0).values.tolist()
    crop = arr[y_min:y_max + 1, x_min:x_max + 1]

    # 第 4 步：保持长宽比等比缩放，使最长边等于 20 像素（严格还原 MNIST 的 20x20 内容区）
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    crop_pil = Image.fromarray(crop.byte().numpy()).resize((new_w, new_h), Image.Resampling.BILINEAR)
    resized = torch.tensor(bytearray(crop_pil.tobytes()), dtype=torch.float32).reshape(new_h, new_w)

    # 贴入 28x28 纯黑画布中心，并用“像素质心（Center of Mass）”微调居中（MNIST 官方居中算法！）
    canvas = torch.zeros((28, 28), dtype=torch.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized

    # 质心平移：把墨水重心精准对齐到 28x28 画布中心 (13.5, 13.5)
    ys = torch.arange(28, dtype=torch.float32).unsqueeze(1)
    xs = torch.arange(28, dtype=torch.float32).unsqueeze(0)
    mass = canvas.sum()
    cy = (canvas * ys).sum() / mass
    cx = (canvas * xs).sum() / mass
    shift_y = int(round(13.5 - cy.item()))
    shift_x = int(round(13.5 - cx.item()))
    canvas = torch.roll(canvas, shifts=(shift_y, shift_x), dims=(0, 1))

    # 第 5 步：缩放到 [0.0, 1.0]，并升维成模型要求的 4 维张量 (1, 1, 28, 28)
    tensor_4d = (canvas / 255.0).unsqueeze(0).unsqueeze(0)
    return tensor_4d


def print_ascii_28x28(tensor_4d):
    """在终端用字符画直观预览预处理后的 28x28 黑底白字图像，方便肉眼排错！"""
    chars = ' .:-=+*#%@'
    grid = tensor_4d.squeeze()  # (28, 28)
    print('--- 预处理后送入 LeNet 的 28x28 预览图（请确认黑底白字且居中） ---')
    for row in range(0, 28, 2):  # 每隔 2 行打印一次，防止终端字符纵向拉太长
        line = ''
        for col in range(28):
            val = grid[row, col].item()
            idx = min(len(chars) - 1, int(val * len(chars)))
            line += chars[idx] * 2
        print(line)


# ==================== 模块 5：加载模型并预测单张手写数字图片 ====================
def predict_image(model, img_path, device):
    print(f'================ 正在识别手写图片: {img_path} ================')
    tensor_4d = preprocess_handwritten_image(img_path)
    print_ascii_28x28(tensor_4d)

    model.eval()
    with torch.no_grad():
        logits = model(tensor_4d.to(device))            # (1, 10) 原始打分
        probs = F.softmax(logits, dim=1).squeeze(0)     # (10,) 转为 0~9 的概率分布（和为 1）
        top3_probs, top3_digits = torch.topk(probs, k=3)

    best_digit = top3_digits[0].item()
    best_prob = top3_probs[0].item()
    print(f'>>> 预测结果: 数字 【{best_digit}】 （置信度: {best_prob * 100:.2f}%）')
    print('>>> Top-3 候选概率:', ', '.join(f'{d.item()}: {p.item()*100:.2f}%' for d, p in zip(top3_digits, top3_probs)))
    print()


def create_demo_handwritten_image(save_path):
    """模拟用户在 Windows 画图里随手画的一张“白底黑字、偏在右上角”的手写数字 7"""
    img = Image.new('RGB', (200, 200), color=(255, 255, 255))  # 白底
    draw = ImageDraw.Draw(img)
    # 故意画在右上角偏离中心，测试我们预处理管线的“反色 + 裁剪 + 质心居中”威力！
    draw.line([(95, 35), (170, 35)], fill=(0, 0, 0), width=14)   # 数字 7 的顶横
    draw.line([(170, 35), (118, 135)], fill=(0, 0, 0), width=14) # 数字 7 的斜竖
    img.save(save_path)


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 解析命令行参数：支持 --retrain 重新训练，或直接传入图片路径做识别
    retrain = '--retrain' in sys.argv
    user_imgs = [arg for arg in sys.argv[1:] if not arg.startswith('--')]

    # 如果还没有权重文件或指定了 --retrain，就先训练并保存；否则直接秒加载！
    if retrain or not os.path.exists(MODEL_PATH):
        model = train_and_save(device=device, num_epochs=5, lr=1e-3, batch_size=256)
    else:
        print(f'[快速加载] 发现已保存的权重文件，直接加载: {MODEL_PATH}\n')
        model = MyLeNet().to(device)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))

    if user_imgs:
        for path in user_imgs:
            predict_image(model, path, device)
    else:
        # 没有传图片时，自动生成一张模拟手画的白底黑字数字 7 做端到端自测！
        demo_path = os.path.join(BASE_DIR, 'demo_handwritten_7.png')
        create_demo_handwritten_image(demo_path)
        predict_image(model, demo_path, device)
        print(f'提示：现在你可以用 Windows“画图”随便画一个粗笔画黑字数字保存为 my_digit.png，然后运行：')
        print(f'  python "{os.path.abspath(__file__)}" my_digit.png')

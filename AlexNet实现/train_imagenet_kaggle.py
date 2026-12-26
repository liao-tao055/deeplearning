# Kaggle 0 元免费 GPU（T4 x2 / P100）现代优化版：AlexNet-BN 训练真实 150GB ImageNet-1K（1000 类）
# 现代优化升级（告别 2012 古董慢收敛配方）：
#   1) 全层加入 BatchNorm2d / BatchNorm1d（批量规范化）+ Kaiming 初始化：训练稳、收敛快 2~3 倍
#   2) Linear Warmup（前 2 轮线性预热）+ CosineAnnealingLR（余弦退火学习率）：平滑降学习率，最终精度更高
#   3) Label Smoothing=0.1（标签平滑交叉熵）+ BN/偏置免权重衰减：有效抑制 1000 类过拟合
#   4) 自动启用 T4 x2 双卡 DataParallel + FP16 混合精度（AMP）+ 最优/最新双断点自动保存与跨会话接力续训
#
# Kaggle 上运行步骤：
#   1) 竞赛页点同意规则：https://www.kaggle.com/competitions/imagenet-object-localization-challenge
#   2) 右侧 "+ Add Input" -> Competitions -> 添加 "imagenet-object-localization-challenge"（0 秒挂载 167GB）
#   3) 右侧 "Session options" -> Accelerator 选 "GPU T4 x2"（推荐）或 "GPU P100"
#   4) 首次运行保持 SMOKE_TEST = True（30 秒冒烟验证），通过后改 False 并点右上角 "Save Version -> Save & Run All"

import csv
import os
import time
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms


# ==================== 0. 核心运行配置（按需调整这里即可） ====================
SMOKE_TEST = True           # True：先跑 20 批训练 + 10 批验证（约 30 秒验证全流程）；正式挂机改为 False
TOTAL_EPOCHS = 60           # 完整训练总周期（加 BN + 余弦退火后，60 轮即可超越原论文 90 轮效果）
EPOCHS_PER_RUN = 15         # 本次 Kaggle 会话跑几轮（T4 x2 每轮 ~15~25 分钟，15 轮约 4~6 小时，稳在 12h 上限内）
WARMUP_EPOCHS = 2           # 前 2 轮线性预热学习率（从 0.1*LR 平滑升至 LR，防止初期动量震荡）
BATCH_SIZE = 256            # 双卡 T4 x2 总显存 30GB，256（每卡 128）吞吐最稳
LR = 0.05                   # 加入 BatchNorm 后可放心用更大学习率（原论文无 BN 只能用 0.01）
WEIGHT_DECAY = 5e-4         # 权重衰减系数（仅作用于卷积/全连接权重，不对 BN 与偏置衰减）
LABEL_SMOOTHING = 0.1       # 标签平滑（防止对 1000 类过度自信过拟合）
NUM_WORKERS = 4             # Kaggle 免费实例 4 核 CPU，设 4 刚好吃满读图进程

# Kaggle 挂载的官方 150GB ImageNet 固定只读路径
KAGGLE_BASE = '/kaggle/input/imagenet-object-localization-challenge'
TRAIN_DIR = os.path.join(KAGGLE_BASE, 'ILSVRC/Data/CLS-LOC/train')
VAL_DIR = os.path.join(KAGGLE_BASE, 'ILSVRC/Data/CLS-LOC/val')
VAL_CSV = os.path.join(KAGGLE_BASE, 'LOC_val_solution.csv')

# 输出断点路径（保存在 /kaggle/working，关机后在 Output 栏可直接下载）
LATEST_CKPT = '/kaggle/working/alexnet_bn_latest.pth'
BEST_CKPT = '/kaggle/working/alexnet_bn_best.pth'
# 跨会话接力续训时，把上一轮输出挂进 Input 并填它的 .pth 路径；首次训练留空即可
RESUME_CKPT = ''


# ==================== 1. Kaggle 平铺验证集 val/ 专用读取类 ====================
class KaggleImageNetValDataset(Dataset):
    """
    解决 Kaggle 官方 ImageNet 的 val/ 5 万张图全部平铺、且 /kaggle/input 只读无法移动的问题：
    直接解析 LOC_val_solution.csv，按 train_ds.class_to_idx 精确对齐 0~999 类别编号（0 字节额外硬盘开销）。
    """
    def __init__(self, val_dir, val_csv, class_to_idx, transform=None):
        self.transform = transform
        self.samples = []
        with open(val_csv, 'r', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                img_id = row['ImageId'].strip()
                synset_id = row['PredictionString'].strip().split()[0]
                if synset_id in class_to_idx:
                    self.samples.append((os.path.join(val_dir, f'{img_id}.JPEG'), class_to_idx[synset_id]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')  # 强制转 3 通道 RGB，防极少数灰度/CMYK 图报错
        if self.transform is not None:
            img = self.transform(img)
        return img, label


# ==================== 2. 现代优化版 AlexNet-BN（RGB 3×224×224 -> 1000 类） ====================
def build_alexnet_bn(num_classes=1000):
    """
    保留经典 AlexNet 5 卷积 + 3 全连接结构，但融入现代工程优化：
      - 卷积层后接 BatchNorm2d（因 BN 自带偏置项 beta，Conv2d 设 bias=False 更简洁省参）
      - 全连接隐藏层后接 BatchNorm1d + ReLU + Dropout(0.5)
    """
    def conv_bn_relu(c_in, c_out, k, s=1, p=0):
        return [
            nn.Conv2d(c_in, c_out, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        ]

    return nn.Sequential(
        # 阶段 1：224 -> 54 -> MaxPool -> 26
        *conv_bn_relu(3, 96, k=11, s=4, p=1),
        nn.MaxPool2d(kernel_size=3, stride=2),
        # 阶段 2：26 -> 26 -> MaxPool -> 12
        *conv_bn_relu(96, 256, k=5, s=1, p=2),
        nn.MaxPool2d(kernel_size=3, stride=2),
        # 阶段 3：连续三层 3×3 卷积（保持 12×12）-> MaxPool -> 5×5
        *conv_bn_relu(256, 384, k=3, s=1, p=1),
        *conv_bn_relu(384, 384, k=3, s=1, p=1),
        *conv_bn_relu(384, 256, k=3, s=1, p=1),
        nn.MaxPool2d(kernel_size=3, stride=2),
        # 展平与带 BN 的全连接分类头：256 * 5 * 5 = 6400 -> 4096 -> 4096 -> 1000
        nn.Flatten(),
        nn.Linear(256 * 5 * 5, 4096, bias=False),
        nn.BatchNorm1d(4096),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.5),
        nn.Linear(4096, 4096, bias=False),
        nn.BatchNorm1d(4096),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.5),
        nn.Linear(4096, num_classes),
    )


def init_kaiming_weights(model):
    """专为 ReLU + BatchNorm 设计的 Kaiming（何恺明）正态初始化"""
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


def build_optimizer_and_scheduler(model, lr, weight_decay, total_epochs, warmup_epochs):
    """
    1) 参数分组：只对多维权重矩阵做权重衰减，BN 的缩放/平移参数和偏置不做衰减
    2) 学习率调度：前 warmup_epochs 轮线性预热 + 后续余弦退火平滑衰减至 1e-5
    """
    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith('.bias'):
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.SGD(
        [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0},
        ],
        lr=lr,
        momentum=0.9,
        nesterov=True,  # Nesterov 加速动量（比普通动量收敛更稳）
    )

    if warmup_epochs > 0 and total_epochs > warmup_epochs:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_epochs - warmup_epochs, eta_min=1e-5
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(total_epochs, 1), eta_min=1e-5
        )
    return optimizer, scheduler


# ==================== 3. Top-1 / Top-5 评估 ====================
@torch.no_grad()
def evaluate_top1_top5(model, val_loader, device):
    model.eval()
    top1_ok, top5_ok, total = 0, 0, 0
    for X, y in val_loader:
        X = X.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            logits = model(X)
        _, top5_preds = logits.topk(5, dim=1, largest=True, sorted=True)
        top1_ok += (top5_preds[:, 0] == y).sum().item()
        top5_ok += (top5_preds == y.unsqueeze(1)).any(dim=1).sum().item()
        total += y.size(0)
    return top1_ok / total, top5_ok / total


# ==================== 4. Kaggle 主训练流程 ====================
def main():
    if not torch.cuda.is_available():
        raise RuntimeError('未检测到 GPU！请在 Kaggle 右侧 Session options -> Accelerator 选 GPU T4 x2 或 P100。')
    if not os.path.exists(TRAIN_DIR):
        raise FileNotFoundError(
            f'未找到 {TRAIN_DIR}！请先在 Kaggle 右侧 "+ Add Input" 添加竞赛数据集 "imagenet-object-localization-challenge"。'
        )

    device = torch.device('cuda')
    n_gpus = torch.cuda.device_count()
    torch.backends.cudnn.benchmark = True
    print(f'检测到 {n_gpus} 张 GPU: {[torch.cuda.get_device_name(i) for i in range(n_gpus)]}')
    print(f'当前模式: {"【30秒冒烟测试】" if SMOKE_TEST else "【全量 150GB ImageNet 正式训练】"} | AlexNet-BN + CosineLR')

    # 1) 现代数据增强与加载（加入轻度色彩抖动 ColorJitter 增强泛化）
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.08, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
    val_ds = KaggleImageNetValDataset(VAL_DIR, VAL_CSV, train_ds.class_to_idx, transform=val_tf)
    print(f'ImageNet 挂载成功：训练集 {len(train_ds):,} 张（{len(train_ds.classes)} 类）| 验证集 {len(val_ds):,} 张')

    if SMOKE_TEST:
        train_ds = Subset(train_ds, range(min(BATCH_SIZE * 20, len(train_ds))))
        val_ds = Subset(val_ds, range(min(BATCH_SIZE * 10, len(val_ds))))

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,  # drop_last 防最后 1 批仅 1 张图导致 BatchNorm 报错
        persistent_workers=(NUM_WORKERS > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
        persistent_workers=(NUM_WORKERS > 0),
    )

    # 2) 构建 AlexNet-BN 模型并启用多卡并行
    base_model = build_alexnet_bn(num_classes=1000)
    init_kaiming_weights(base_model)
    base_model = base_model.to(device)
    model = nn.DataParallel(base_model) if n_gpus > 1 else base_model

    # 3) 优化器、预热+余弦退火调度器、标签平滑损失、混合精度缩放器
    optimizer, scheduler = build_optimizer_and_scheduler(
        model, lr=LR, weight_decay=WEIGHT_DECAY,
        total_epochs=TOTAL_EPOCHS, warmup_epochs=WARMUP_EPOCHS
    )
    loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler('cuda')

    # 4) 跨会话断点自动恢复
    start_epoch = 1
    best_top1 = 0.0
    load_path = RESUME_CKPT if (RESUME_CKPT and os.path.exists(RESUME_CKPT)) else (LATEST_CKPT if os.path.exists(LATEST_CKPT) else '')
    if load_path:
        ckpt = torch.load(load_path, map_location=device)
        raw = model.module if isinstance(model, nn.DataParallel) else model
        raw.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        best_top1 = ckpt.get('best_top1', 0.0)
        print(f'已从断点 {load_path} 恢复：继续训练第 {start_epoch} 轮（历史最佳 Top-1: {best_top1*100:.2f}%）')

    end_epoch = 1 if SMOKE_TEST else min(start_epoch + EPOCHS_PER_RUN - 1, TOTAL_EPOCHS)
    for epoch in range(start_epoch, end_epoch + 1):
        model.train()
        t0 = time.time()
        loss_sum, seen = 0.0, 0
        curr_lr = optimizer.param_groups[0]['lr']
        log_every = 5 if SMOKE_TEST else 400

        for step, (X, y) in enumerate(train_loader, 1):
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda'):
                y_hat = model(X)
                loss = loss_fn(y_hat, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += loss.item() * y.size(0)
            seen += y.size(0)
            if step % log_every == 0 or step == len(train_loader):
                speed = seen / max(time.time() - t0, 1e-6)
                print(
                    f'  [Epoch {epoch:2d}/{TOTAL_EPOCHS} | lr={curr_lr:.5f}] '
                    f'step {step:4d}/{len(train_loader)} | loss: {loss_sum / seen:.4f} | 吞吐: {speed:.0f} imgs/s'
                )

        scheduler.step()
        top1, top5 = evaluate_top1_top5(model, val_loader, device)
        elapsed_min = (time.time() - t0) / 60.0
        print(
            f'>>> Epoch {epoch:2d}/{TOTAL_EPOCHS} 完成（耗时 {elapsed_min:.2f} min）'
            f' | Val Top-1: {top1 * 100:.2f}% | Val Top-5: {top5 * 100:.2f}%'
        )

        # 保存最新断点（跨会话接力用）与历史最佳模型权重
        raw_state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
        is_best = top1 > best_top1
        best_top1 = max(best_top1, top1)
        payload = {
            'epoch': epoch,
            'model': raw_state,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'val_top1': top1,
            'val_top5': top5,
            'best_top1': best_top1,
        }
        torch.save(payload, LATEST_CKPT)
        if is_best:
            torch.save(payload, BEST_CKPT)
            print(f'    ★ 刷新最高验证准确率！已更新最佳模型 -> {BEST_CKPT}')

    if SMOKE_TEST:
        print('\n冒烟测试全流程通过！现在把第 25 行 SMOKE_TEST 改为 False，点右上角 "Save & Run All" 后台正式开跑！')


if __name__ == '__main__':
    main()

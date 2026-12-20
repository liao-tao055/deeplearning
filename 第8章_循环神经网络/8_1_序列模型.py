import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

# 固定随机种子，保证每次运行结果可复现
torch.manual_seed(42)

# ==========================================
# 1. 生成合成时间序列数据：x_t = sin(0.01 * t) + 噪声
# ==========================================
T = 1000  # 总时间步数
time = torch.arange(1, T + 1, dtype=torch.float32)  # [1, 2, ..., 1000]
# torch.normal(mean=0, std=0.2, size=(T,)) 生成均值0、标准差0.2的正态分布噪声
x = torch.sin(0.01 * time) + torch.normal(0.0, 0.2, (T,))

# ==========================================
# 2. 用滑动窗口构造“特征-标签”对（自回归模型策略）
#    嵌入维度 tau = 4：用过去4个时刻的值预测当前时刻的值
#    特征: [x_{t-4}, x_{t-3}, x_{t-2}, x_{t-1}] -> 标签: x_t
# ==========================================
tau = 4
features = torch.zeros((T - tau, tau))  # 形状: (996, 4)
for i in range(tau):
    # 第 i 列放入从索引 i 到 T - tau + i - 1 的片段
    features[:, i] = x[i : T - tau + i]
labels = x[tau:].reshape((-1, 1))  # 形状: (996, 1)，对应 x_5 到 x_1000

print(f"原始序列长度 T = {T}")
print(f"构造后的特征矩阵 features 形状: {tuple(features.shape)}, 标签 labels 形状: {tuple(labels.shape)}")
print(f"第 1 个样本特征 (x1~x4): {features[0].tolist()}")
print(f"第 1 个样本标签 (x5)   : {labels[0].item():.4f}\n")

# 仅使用前 n_train = 600 个样本作为训练集（严格遵守时间顺序，不偷看未来数据）
# 注意：前 600 个样本用到的最晚时刻是 x_{600+4} = x_{604}
batch_size, n_train = 16, 600
train_dataset = TensorDataset(features[:n_train], labels[:n_train])
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# ==========================================
# 3. 定义多层感知机（MLP）网络与损失函数
# ==========================================
def init_weights(m):
    if isinstance(m, nn.Linear):
        # Xavier 均匀初始化，保持前向/反向传播方差稳定
        nn.init.xavier_uniform_(m.weight)

net = nn.Sequential(
    nn.Linear(tau, 10),
    nn.ReLU(),
    nn.Linear(10, 1),
)
net.apply(init_weights)

# reduction='none' 表示不自动汇总，返回每个样本各自的平方误差 (y_hat - y)^2
# 注意：PyTorch 的 MSELoss 不带系数 1/2
loss_fn = nn.MSELoss(reduction="none")
optimizer = torch.optim.Adam(net.parameters(), lr=0.01)

# ==========================================
# 4. 训练模型（5 个 epoch）
# ==========================================
def evaluate_mse(model, data_loader):
    model.eval()
    total_loss, total_count = 0.0, 0
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            l = loss_fn(model(X_batch), y_batch)
            total_loss += l.sum().item()
            total_count += y_batch.numel()
    model.train()
    return total_loss / total_count

print("=== 开始训练（仅使用前 600 个样本）===")
epochs = 5
for epoch in range(epochs):
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()          # 清空上一步残留梯度
        y_hat = net(X_batch)           # 前向传播
        l = loss_fn(y_hat, y_batch)    # 计算逐样本平方误差
        l.sum().backward()             # 求和后反向传播（与教材保持一致）
        optimizer.step()               # 更新参数
    train_mse = evaluate_mse(net, train_loader)
    print(f"epoch {epoch + 1}, train MSE loss: {train_mse:.6f}")

# ==========================================
# 5. 对比：单步预测（1-step） vs 连续多步预测（multistep）
# ==========================================
net.eval()
with torch.no_grad():
    # 单步预测：每一步都用“真实的”过去 4 个观测值去预测下一步
    onestep_preds = net(features).reshape(-1)  # 对应预测 x_5 到 x_1000（共 996 个点）

    # 连续多步预测：观测只给到 x_604，从 x_605 开始只能把“自己算出的预测值”喂回模型
    multistep_preds = torch.zeros(T)
    multistep_preds[: n_train + tau] = x[: n_train + tau]  # 索引 0..603 填入真实值 x_1..x_604
    for i in range(n_train + tau, T):
        # 取出过去 tau=4 个值（逐渐全变成模型自己的预测值）
        window = multistep_preds[i - tau : i].reshape((1, -1))
        multistep_preds[i] = net(window).item()

# 在未见过的测试区间（时间步 605 ~ 1000，对应索引 604 ~ 999）比较误差
true_future = x[n_train + tau :]
onestep_future = onestep_preds[n_train:]
multistep_future = multistep_preds[n_train + tau :]

onestep_test_mse = ((onestep_future - true_future) ** 2).mean().item()
multistep_test_mse = ((multistep_future - true_future) ** 2).mean().item()

print("\n=== 测试区间（时间步 605~1000）预测效果对比 ===")
print(f"单步预测（始终喂真实历史）测试 MSE : {onestep_test_mse:.6f}")
print(f"多步滚动预测（喂自己预测值）测试 MSE: {multistep_test_mse:.6f}")
print("\n抽样观察几个时间步的数值变化（可以看到多步预测很快坍塌为一个常数）：")
print(f"{'时间步 t':>8} | {'真实值 x_t':>10} | {'单步预测':>10} | {'多步滚动预测':>12}")
print("-" * 50)
for t_step in [605, 606, 608, 612, 620, 650, 700, 800, 900]:
    idx = t_step - 1  # 0-based 索引
    print(
        f"{t_step:>8} | {x[idx].item():>10.4f} | "
        f"{onestep_preds[idx - tau].item():>10.4f} | {multistep_preds[idx].item():>12.4f}"
    )

# ==========================================
# 6. 系统检验 k 步预测（k = 1, 4, 16, 64）的误差累积规律
# ==========================================
max_steps = 64
# 每一行代表一个起点：前 tau=4 列是真实观测，后 max_steps=64 列依次是第 1~64 步预测
num_windows = T - tau - max_steps + 1
kstep_matrix = torch.zeros((num_windows, tau + max_steps))

for i in range(tau):
    kstep_matrix[:, i] = x[i : i + num_windows]

with torch.no_grad():
    for i in range(tau, tau + max_steps):
        # 用前 4 列预测当前列，前 4 列里包含越来越多“上一步自己的预测”
        kstep_matrix[:, i] = net(kstep_matrix[:, i - tau : i]).reshape(-1)

print("\n=== k 步预测误差随步长 k 的变化（全局统计）===")
for k in (1, 4, 16, 64):
    # 第 k 步预测存放在列索引 (tau + k - 1)
    preds_k = kstep_matrix[:, tau + k - 1]
    # 对应的真实值区间
    truth_k = x[tau + k - 1 : tau + k - 1 + num_windows]
    mse_k = ((preds_k - truth_k) ** 2).mean().item()
    print(f"k = {k:>2} 步预测平均 MSE: {mse_k:.6f}")

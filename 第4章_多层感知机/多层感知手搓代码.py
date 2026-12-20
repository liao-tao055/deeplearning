import os
import torch
from torch import nn
import torchvision
from torchvision import transforms
from torch.utils import data
from d2l import torch as d2l
if __name__ == '__main__':

#1.加载数据迭代器（直接读取第3章本地数据，一次性矢量化转成 0~1 张量，避免每轮 7 万次逐张转 PIL 图片卡顿）
 root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "第3章_线性神经网络", "data")
 raw_train = torchvision.datasets.FashionMNIST(root=root, train=True, download=False)
 raw_test  = torchvision.datasets.FashionMNIST(root=root, train=False, download=False)
 mnist_train = data.TensorDataset(raw_train.data.unsqueeze(1).float() / 255.0, raw_train.targets)
 mnist_test  = data.TensorDataset(raw_test.data.unsqueeze(1).float() / 255.0, raw_test.targets)

 batch_size=256
 train_iter = data.DataLoader(mnist_train, batch_size, shuffle=True, num_workers=0)
 test_iter  = data.DataLoader(mnist_test, batch_size, shuffle=False, num_workers=0)

#2.初始化模型
 num_input,num_output,num_hiddens=28*28,10,256

 w1=nn.Parameter(torch.randn(num_input,num_hiddens,requires_grad=True)*0.01)
 b1=nn.Parameter(torch.randn(1,num_hiddens,requires_grad=True))
 w2=nn.Parameter(torch.randn(num_hiddens,num_output,requires_grad=True)*0.01)
 b2=nn.Parameter(torch.randn(1,num_output,requires_grad=True))

#3.定义激活函数
 def relu(x):
    a=torch.zeros_like(x)
    return torch.max(x,a)

#5.定义模型
 def net(X):
        X=X.reshape(-1,num_input)
        y1=relu(torch.matmul(X,w1)+b1)
        y_hat=torch.matmul(y1,w2)+b2
        return y_hat

#6.损失函数----交叉熵损失函数
 loss=nn.CrossEntropyLoss(reduction='none') 

 params=[w1,b1,w2,b2]
 lr=0.1

 updater=torch.optim.SGD(params,lr=lr)


 def accuracy_num(y_hat,y):
     prey=y_hat.argmax(axis=1)
     cmp=prey.type(y.dtype)==y
     return float(cmp.sum())
#6.开始训练
 num_epoh=10

 # 准备列表，用来记录每一轮的指标，方便最后画曲线图
 epochs_list = []       # 记录第几轮 [1, 2, ..., num_epoh]
 train_loss_list = []   # 记录每轮的平均训练损失
 train_acc_list = []    # 记录每轮的训练准确率
 test_acc_list = []     # 记录每轮的测试准确率

 for epoh in range(num_epoh):
    epoh_accuracy_train,epoh_accuracy_test=[],[]
    l_train=0
    train_total=0 
    test_total=0 

    for X,y in train_iter:
        y_hat=net(X)
        #训练正确的数量累加
        eoph_ture_train=accuracy_num(y_hat,y)
        epoh_accuracy_train.append(eoph_ture_train)

        #训练的损失与样本数累加
        l=loss(y_hat,y)
        l_train += float(l.sum().detach())
        train_total += len(y)

        updater.zero_grad()
        l.mean().backward()
        updater.step()

    with torch.no_grad():
         for X,y in test_iter:#测试准确率
                test_total += len(y)
                y_hat=net(X)
                eoph_ture_test=accuracy_num(y_hat,y)
                epoh_accuracy_test.append(eoph_ture_test)
    #训练正确率，测试正确率，平均损失
    train_ture_epoh=sum(epoh_accuracy_train)/train_total
    test_ture_eoph=sum(epoh_accuracy_test)/test_total
    l_eoph=l_train/train_total
    print(f"第{epoh+1}轮，训练正确率{train_ture_epoh:.4f}，测试正确率{test_ture_eoph:.4f}，平均损失{l_eoph:.4f}")

    # 把本轮算出来的 3 个指标存进列表里
    epochs_list.append(epoh + 1)
    train_loss_list.append(l_eoph)
    train_acc_list.append(train_ture_epoh)
    test_acc_list.append(test_ture_eoph)

 # ================= 7. 可视化展示 =================
 # 设置支持中文显示的字体（微软雅黑/黑体），防止图表中文变成方块乱码
 d2l.plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
 d2l.plt.rcParams['axes.unicode_minus'] = False

 # 【图1】绘制训练损失、训练准确率、测试准确率的变化曲线（同课本风格）
 d2l.plot(
     epochs_list,
     [train_loss_list, train_acc_list, test_acc_list],
     xlabel='训练轮次 (epoch)',
     ylabel='数值',
     xlim=[1, num_epoh],
     ylim=[0.1, 1.0],
     legend=['训练损失 (train loss)', '训练准确率 (train acc)', '测试准确率 (test acc)'],
     figsize=(6, 4),
 )
 d2l.plt.title('多层感知机 (MLP) 训练过程曲线')

 # 【图2】抽取测试集前 8 张衣服图片，直观对比“真实类别 vs 模型预测”
 X_sample, y_sample = next(iter(test_iter))              # 取出第一批测试图片和真实标签
 with torch.no_grad():
     preds_idx = net(X_sample).argmax(axis=1)            # 让训练好的模型预测类别编号
 true_names = d2l.get_fashion_mnist_labels(y_sample)     # 数字编号转英文衣物名（真实）
 pred_names = d2l.get_fashion_mnist_labels(preds_idx)    # 数字编号转英文衣物名（预测）

 n_show = 8                                              # 展示前 8 张图
 _, axes = d2l.plt.subplots(1, n_show, figsize=(12, 2.5))
 for i in range(n_show):
     axes[i].imshow(X_sample[i].squeeze(0).numpy(), cmap='gray')  # 画出 28x28 灰度图
     axes[i].axis('off')                                          # 隐藏坐标轴刻度
     is_ok = (preds_idx[i] == y_sample[i]).item()                 # 判断这张图猜对了没有
     color = 'green' if is_ok else 'red'                          # 猜对标绿色，猜错标红色
     axes[i].set_title(f'真实: {true_names[i]}\n预测: {pred_names[i]}', color=color, fontsize=9)
 d2l.plt.suptitle('测试集抽样预测结果（绿色=猜对，红色=猜错）', fontsize=12)
 d2l.plt.tight_layout()

 # 弹出窗口显示上面两张图
 d2l.plt.show()




                
              
         
         





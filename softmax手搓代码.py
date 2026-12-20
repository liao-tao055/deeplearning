import torch
from d2l import torch as d2l
import os
import torchvision
from torchvision import transforms
from torch.utils import data

#1。加载数据集(不会)

def data_load(batch_size):
   
    
    # 2. 用 DataLoader 包装成数据迭代器（Windows 下 num_workers=0 更快、更稳）
    train_iter = data.DataLoader(mnist_train, batch_size, shuffle=True,  num_workers=0)
    test_iter  = data.DataLoader(mnist_test,  batch_size, shuffle=False, num_workers=0)
    return train_iter, test_iter



# 1. 下载/读取数据集（download=True：本地没有就自动下载，有就直接读）

 # 数据集存放路径：复用 3.5 已下载好的 data 文件夹
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "第3章_线性神经网络", "data")
trans = transforms.ToTensor()   # 把图片转成张量，像素缩放到 0~1

mnist_train = torchvision.datasets.FashionMNIST(root=root, train=True,  transform=trans, download=True)
mnist_test  = torchvision.datasets.FashionMNIST(root=root, train=False, transform=trans, download=True)
batch_size=256
train_iter, test_iter=data_load(batch_size)



#2.模型初始化
num_imput=28*28
num_output=10
w=torch.normal(0,0.01,size=(num_imput,num_output),requires_grad=True)
b=torch.zeros(num_output,requires_grad=True)


def softmax(X):
    X_exp=torch.exp(X)
    sum_1=X_exp.sum(axis=1,keepdim=True)
    return X_exp/sum_1


def net(X):
   "返回y_hat"
   return softmax(torch.matmul(X.reshape(-1,w.shape[0]),w)+b)#将图片张量转化成向量

def loss(y_hat,y):
    "计算损失函数"
    return -torch.log(y_hat[range(len(y_hat)),y])
def accurary_num(y_hat,y):
    y_hat=y_hat.argmax(axis=1)#返回索引
    cmp=y_hat.type(y.dtype)==y
    return float(cmp.sum())

#3.模型迭代
lr = 0.1
updater = torch.optim.SGD([w, b], lr=lr)   # 把需要训练的参数 w、b 交给它管理
num_epoh=10
train_num=len(mnist_train)
text_num=len(mnist_test)
epoh_math = torch.zeros((num_epoh, 3))   # 10 行 3 列的全 0 矩阵

for epoh in range(num_epoh):


    epoh_true_num=0
    l_means_same_epoh=[]

    for X,y in train_iter:
        y_hat=net(X)

       #统计正确数量
        cmp=accurary_num(y_hat,y)
        epoh_true_num += cmp

        #更新参数
        l=loss(y_hat,y)
        l_means_same_epoh.append(float(l.sum().detach()))

        updater.zero_grad()
        l.mean().backward()
        updater.step()

    with torch.no_grad():

        #训练正确率
        accurary_train=epoh_true_num/train_num

        #平均损失函数
        l_means_epoh=sum(l_means_same_epoh)/train_num

        #预测的正确率
        test_true_num=0
        for X_test,y_test in test_iter:
           y_hat_test=net(X_test)
           test_true_num += accurary_num(y_hat_test,y_test)
        accurary_test=test_true_num/text_num
        


        #每一轮的数学指标
        epoh_math[epoh]=torch.tensor([accurary_train,l_means_epoh,accurary_test])
        print(f'epoch {epoh + 1}: train_acc={accurary_train:.4f}, loss={l_means_epoh:.4f}, test_acc={accurary_test:.4f}')




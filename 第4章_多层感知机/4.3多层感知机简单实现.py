import os
import torch
from torch import nn
from torch.utils import data
import torchvision
from torchvision import transforms
# 加载数据
def data_load(batch_size):#加载数据的
    # 数据集存放路径：复用 3.5 已下载好的 data 文件夹
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "第3章_线性神经网络", "data")
    trans = transforms.ToTensor()   # 把图片转成张量，像素缩放到 0~1

    mnist_train = torchvision.datasets.FashionMNIST(root=root, train=True,  transform=trans, download=True)
    mnist_test  = torchvision.datasets.FashionMNIST(root=root, train=False, transform=trans, download=True)

    # 用 DataLoader 把数据集打包成按 batch_size 切分的批量迭代器
    # 注：这里未写 if __name__ == '__main__':，Windows 下默认 num_workers=0 最稳妥，不会报多进程错误
    train_iter = data.DataLoader(mnist_train, batch_size=batch_size, shuffle=True)
    test_iter  = data.DataLoader(mnist_test,  batch_size=batch_size, shuffle=False)
    return train_iter, test_iter
def choose(m):#初始化参数
    if type(m)==nn.Linear:
        nn.init.normal_(m.weight,std=0.01)
def accaracy(y_hat,y):#返回每一小批次的正确数量
   y_hat=y_hat.argmax(axis=1)
   mcp=y_hat.type(y.dtype)==y
   return mcp.sum().item()

batch_size = 256
train_iter, test_iter = data_load(batch_size) #加载数据与数据迭代器

net=nn.Sequential(nn.Flatten(),
                  nn.Linear(784,256),
                  nn.ReLU(),
                  nn.Linear(256,10))
net.apply(choose)  #定义网络与初始化参数

loss=nn.CrossEntropyLoss(reduction='none') #定义损失函数，重点是reduction='none'

lr=0.1
updater=torch.optim.SGD(net.parameters(),lr) #定义参数更新器，将net的参数进行更新，但是要先把l求均值（batch_size个样本）默认是不求均值的。

#训练   
num_epohs=10

for epoh in range(num_epohs):
     #训练集
    net.train()

    train_true_num=0
    y_train=0

    test_true_num=0
    y_test=0

    l_epoh=0
    for x,y in train_iter:
         y_hat=net(x)
         train_true_epoh=accaracy(y_hat,y)
         train_true_num += train_true_epoh
         
         y_train += len(y)

         l=loss(y_hat,y)
         l_epoh += l.sum().item()
        #更新参数(走路)
         updater.zero_grad()
         l.mean().backward()
         updater.step()
    
    net.eval()
    with torch.no_grad():
        for x,y in test_iter:
            y_hat=net(x)
            test_true_num += accaracy(y_hat,y)
            y_test += len(y)

    train_ture_epoh=train_true_num/y_train
    test_ture_eoph=test_true_num/y_test
    l_epoh_mean=l_epoh/y_train
    print(f"第{epoh+1}轮，训练正确率{train_ture_epoh:.4f}，测试正确率{test_ture_eoph:.4f}，平均损失{l_epoh_mean:.4f}")
        

    
        








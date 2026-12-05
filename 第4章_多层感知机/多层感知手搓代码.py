import os
import torch
from torch import nn
import torchvision
from torchvision import transforms
from torch.utils import data
from d2l import torch as d2l
if __name__ == '__main__':

#1.加载数据迭代器（直接读取第3章已下载的本地数据，Windows下 num_workers=0 不反复重启子进程，速度快几十倍）
 root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "第3章_线性神经网络", "data")
 trans = transforms.ToTensor()
 mnist_train = torchvision.datasets.FashionMNIST(root=root, train=True, transform=trans, download=False)
 mnist_test  = torchvision.datasets.FashionMNIST(root=root, train=False, transform=trans, download=False)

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

#想要加入训练准确率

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
    print(f"第{epoh+1}论，训练正确率{train_ture_epoh}，测试正确率{test_ture_eoph}，平均损失{l_eoph}")




                
              
         
         





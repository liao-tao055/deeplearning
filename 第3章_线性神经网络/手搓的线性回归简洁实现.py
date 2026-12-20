import numpy as np
import torch
from torch import nn
from torch.utils import data
from d2l import torch as d2l

def load_array(data_array,batch_size):
   dataset=data.TensorDataset(*data_array)
   return data.DataLoader(dataset,batch_size,shuffle=True)

if __name__=="__main__":
    ture_w=torch.tensor([2,-3.4])
    ture_b=4.2
    features,labels=d2l.synthetic_data(ture_w,ture_b,1000)

    #3.2读取数据集
    batch_size=10
    data_iter=load_array((features,labels),batch_size)
    print(next(iter(data_iter)))

    #3.3定义模型
    net=nn.Sequential(nn.Linear(2,1))

    #3.4初始化模型
    net[0].weight.data.normal_(0,0.01)
    net[0].bias.data.fill_(0)

    #3.5损失函数
    loss=nn.MSELoss()

    #3.6定义优化算法
    trainer=torch.optim.SGD(net.parameters(),lr=0.03)

    #3.7训练
    num_epochs=3
    for epoch in range(num_epochs):
        for X,y in data_iter:
            l=loss(net(X),y)
            trainer.zero_grad()
            l.backward()
            trainer.step()
        l=loss(net(features),labels)
        print(f"整体迭代次数{epoch+1},loss{l:f}")
    w=net[0].weight.data
    b=net[0].bias.data

    print(f'w的误差为{ture_w-w.reshape(ture_w.shape)}')
    print(f'b的误差为{ture_b-b}')
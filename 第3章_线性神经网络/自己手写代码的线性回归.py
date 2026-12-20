#3.2线性回归代码
import torch
from d2l import torch as d2l
import random

#建立人工数据集 y=Xw+b+噪声
def synthetic_data(w, b, num_examples):
    X=torch.normal(0,1,(num_examples,len(w)))
    y=torch.matmul(X,w)+b
    y+=torch.normal(0,0.01,y.shape)
    return X,y.reshape((-1,1))
#小批量随机梯度下降抽取样本
def data_iter(bathe_size,X,y):
    num_examples=len(X)
    indices=list(range(num_examples))
    random.shuffle(indices)
    for i in range(0,num_examples,bathe_size):
        bathe_indise=torch.tensor(
            indices[i:min(i+bathe_size,num_examples)]
        )
        yield X[bathe_indise],y[bathe_indise]#yield让函数变成生成器，每一次交出一小批数据
#线性模型
def linreg(X,w,b):
    return torch.matmul(X,w)+b
 
#损失函数
def loss_f(y_hat,y):
    return (y_hat-y)**2*0.5
#SGD
def sgd(params,lr,batch_size):
    with torch.no_grad():
      for param in params:
          param -=lr*param.grad/batch_size
          param.grad.zero_()


if __name__=="__main__":
    #1.生成数据集
     ture_w=torch.tensor([2,-3.4])
     ture_b=4.2
     features,label=synthetic_data(ture_w,ture_b,1000)
     print("features:",features[0],"\nlabel",label[0])

    #2.小批量随机梯度下降读取数据集
     batch_size=10
     for X,y in data_iter(batch_size,features,label):
       print(X,"\n",y )
       break

    #3.初始化参数
     lr=0.03
     num_iter=3
     w=torch.normal(0,0.01,size=(2,1),requires_grad=True)
     b=torch.zeros(1,requires_grad=True)  

    #4.迭代
     for epoch in range(num_iter):
         for X,y in data_iter(batch_size,features,label):
             f=loss_f(linreg(X,w,b),y)
             f.sum().backward()
             sgd([w,b],lr,batch_size)
         with torch.no_grad():
          train=loss_f(linreg(features,w,b),label)
          print(f"整体迭代次数为{epoch+1},平均损失{float(train.mean())}")
     print(f"w的估计误差为{ture_w-w.reshape(ture_w.shape)}")
     print(f"b的估计误差为{ture_b-b}")

   
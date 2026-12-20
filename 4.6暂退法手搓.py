import torch
from torch import nn  # 导入神经网络模块







# 隐藏层暂退函数
def dropout(X,p):
    assert 0<=p<=1
    if p==1:
        return torch.zeros_like(X)
    if p==0:
        return X
    mask=(torch.rand(X.shape)>p).float()#float()将True转化成1，false转化成0
    return mask*X/(1-p)

#自定义神经网络类
#nn.module 这个是父类，Net是
class Net(nn.module):
      def __init__(self, num_inputs, num_outputs, num_hiddens1, num_hiddens2,
                     dropout1=0.2, dropout2=0.5, is_training=True):
           
           super().__init__()

           #数字特征
           self.num_inputs=num_inputs

           self.training=is_training

           self.num_outputs=num_outputs
           self.dropout1=dropout1
           self.dropout2=dropout2
           #模型样式
           self.lin1=nn.Linear(num_inputs,num_hiddens1)
           self.lin2=nn.Linear(num_hiddens1,num_hiddens2)
           self.lin3=nn.Linear(num_hiddens2,num_outputs)
           self.relu=nn.ReLU()

      def forward(self,X):
           H1=self.relu(self.lin1(X.reshape((-1,self.num_inputs))))#展平X，并进行H1的计算
           if self.training is True:
                H1=dropout(H1,self.dropout1)
           H2=self.relu(self.lin2(H1))
           if self.training is True:
                H2=dropout(H2,self.dropout2)
           out=self.lin3(H2)
           return out

def build_self_net(dropout1,dropout2):

  net=nn.Sequential(
     nn.Flatten(),
     nn.Linear(784,256),
     nn.ReLU(),
     nn.Dropout(dropout1),
     nn.Linear(256,256),
     nn.ReLU(),
     nn.Dropout(dropout2),
     nn.Linear(256,10),
     )    #定义模型流程
  def init_weights(m):
      if type(m)==nn.Linear:
        nn.init.normal(m.weight,std=0.01)
  net.apply(init_weights)#模型初始化
  return net


           



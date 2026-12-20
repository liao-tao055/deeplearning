import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

# 模块1----设计模型
class mylenet(nn.Module):
    def __init__(self):
        #利用现代改良版的激活函数relu(),还有池化层利用了maxpool2d()
        super().__init__()
        #两个卷积层
        self.conv1=nn.Conv2d(in_channels=1,out_channels=32,kernel_size=5,padding=2)
        self.pool1=nn.MaxPool2d(kernel_size=2,stride=2)
        self.conv2=nn.Conv2d(in_channels=32,out_channels=64,kernel_size=5)
        self.pool2=nn.MaxPool2d(kernel_size=2,stride=2)
        #3个全连接层
        self.flatten=nn.Flatten()
        self.linear1=nn.Linear(in_features=64*5*5,out_features=120)
        self.linear2=nn.Linear(in_features=120,out_features=84)
        self.linear3=nn.Linear(in_features=84,out_features=10)
        self.dropout=nn.Dropout(p=0.4)

    def forward(self,x):
        x=self.pool1(F.relu(self.conv1(x)))
        x=self.pool2(F.relu(self.conv2(x)))
        x=self.flatten(x)
        x=self.dropout(F.relu(self.linear1(x)))
        x=self.dropout(F.relu(self.linear2(x)))
        logits=self.linear3(x)
        return logits   #CrossEntropyLoss 会自动包含softmax操作 ，所有只需要求出模型输出的结果就可以了
    #以batch_size=256来说，输出的结果就是256*10的原始打分矩阵，CrossEntropyLoss会进行softmax操作并返回一个标量（这一批平均损失值）
    
#  模块2 加载数据
def load_minst_data(batch_size=256):

    train_raw=datasets.MNIST(root=r"E:\深度学习\手写数字识别\Mylenet_data",train=True,download=True)
    test_raw=datasets.MNIST(root=r"E:\深度学习\手写数字识别\Mylenet_data",train=False,download=True)
    
    x_train = train_raw.data.float().unsqueeze(1) / 255.0
    y_train = train_raw.targets
    train_data=TensorDataset(x_train,y_train)
    train_iter=DataLoader(train_data,batch_size=batch_size,shuffle=True)

    x_test = test_raw.data.float().unsqueeze(1) / 255.0
    y_test = test_raw.targets
    test_data=TensorDataset(x_test,y_test)
    test_iter=DataLoader(test_data,batch_size=batch_size,shuffle=False)

    return train_iter,test_iter


#模块3 训练与评估模式


#测试准确率
def eval_acc(model,data_iter,device):
    model.eval()
    correct,total,test_loss=0,0,0.0
    loss=nn.CrossEntropyLoss(reduction="sum")

    with torch.no_grad():
        for x,y in data_iter:
            x,y=x.to(device),y.to(device)
            test_y_hat=model(x)
            l=loss(test_y_hat,y)
            test_loss += l.item()

            preds=test_y_hat.argmax(dim=1)
            correct += (preds==y).sum().item()
            total += y.numel()
    return correct/total,test_loss/total


#关键函数
#训练和保存参数数据与测试集的准确率
def train_save(device,num_epochs=5,lr=1e-3,batch_size=256):
    print("开启MNIST手写数据训练MyLenet")
    torch.manual_seed(42)
    train_iter,test_iter=load_minst_data(batch_size=batch_size)

    #创建模型实例
    model=mylenet().to(device)


    #1  模型初始化
    for m in model.modules():
        if isinstance(m,(nn.Conv2d,nn.Linear)):
            nn.init.kaiming_uniform_(m.weight,nonlinearity='relu')
            nn.init.zeros_(m.bias)

    #定义参数更新器与loss函数
    updater=torch.optim.Adam(model.parameters(),lr=lr)#（采用Adam优化器）
    loss_fn=nn.CrossEntropyLoss()

    #2 开始模型训练
    for epoch in range(num_epochs):
        model.train()
        train_true,train_total,loss_sum=0,0,0.0

        for x,y in train_iter:
            x,y=x.to(device),y.to(device)

            y_hat=model(x)
            l=loss_fn(y_hat,y)


            #反向传播与更新参数
            updater.zero_grad()
            l.backward()
            updater.step()

            with torch.no_grad():
                train_true += (y_hat.argmax(dim=1)==y).sum().item()
                train_total += y.numel()
                loss_sum += l.item()*y.numel()

        test_acc,test_avg_loss=eval_acc(model,test_iter,device)
        

        print(f"第{epoch+1}轮训练，训练准确率为{train_true/train_total:.4f},训练平均损失为{loss_sum/train_total:.4f}")
        print(f"第{epoch+1}轮训练，测试准确率为{test_acc:.4f},测试平均损失为{test_avg_loss:.4f}")

    save_path=r"E:\深度学习\手写数字识别\mylenet_weights.pth"
    torch.save(model.state_dict(),save_path)
    print(f"模型参数已经保存到{save_path}")


    return model

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = train_save(device=device, num_epochs=15, lr=1e-3, batch_size=256)

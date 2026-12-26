import torch
from torch import nn
import csv
from torch.utils.data import Dataset, DataLoader, Subset
import os
from PIL import Image


#1 全局参数
batch_size=256
lr=0.05
weight_decay=5e-4
label_smoothing=0.1
num_worker=4  #4个子进程读图

smoke_test=True  #测试代码是不是跑对了
total_epochs=60

epoch_per_run=15  #每12小时跑15轮，因为60轮要20h，但是电脑只可以开机12h
warmup_epochs=2 #预热轮次

#官方的地址
kaggle_base='/kaggle/input/imagenet-object-localization-challenge'
train_dir=os.path.join(kaggle_base,'ILSVRC/Data/CLS-LOC/train')
val_dir=os.path.join(kaggle_base,'ILSVRC/Data/CLS-LOC/val')
val_solution_csv_dir=os.path.join(kaggle_base,'LOC_val_solution.csv')

latest_ckpt='/kaggle/working/alexnet_bn_latest.pth' #接上断点的数据
best_ckpt = '/kaggle/working/alexnet_bn_best.pth' #val集上面的最好表现的
resume_ckpt=''



#2 val数据读取前置条件,
class kaggle_image_val_dataset(Dataset):
  
  def __init__(self,val_dir,val_csv,class_to_idx,transform=None):
    self.transform=transform
    self.samples=[]
    with open(val_csv,'r',encoding='utf-8') as f:#将打开的文件起一个简称f
      for row in csv.DictReader(f):#DictReader 将第一行当成键，第二行当成值。
        img_id=row['ImageId'].strip()
        synset_id=row['PredictionString'].strip().split()[0]
        if synset_id in class_to_idx:
          self.samples.append(os.path.join(val_dir,f'{img_id}.JPEG'),class_to_idx[synset_id])
    #返回的是（具体的路径，整数编码,共1000个（将n01751748这样的变成65这样的整数label））
     #只占用4MB的内存，不用打开图片，需要使用的时候再打开val图片
    def __len__(self):
      return len(self.samples)

    def __getitem__(self,idx):
      path,label=self.samples[idx]
      img=Image.open(path).convert('RGB')
      if self.transform is not None:#将图片统一成3*224*224的样子
        img=self.transform(img)
      return img , label



# 3 批量规范化与模型架构实现
# 3.1定义好模型

in_channels=3
num_classes=1000


#定义alexnet（批量规范化(本质就是把偏置变成两个参数，并保持数据的稳定性)的alexnet）的模型架构，返回的是模型的具体层级
def alexnet_be_model(in_channels=3,num_classes=1000):
  #定义alexnet的模型架构
  return nn.Sequential(
        #卷积1
        nn.Conv2d(in_channels,out_channels=96,kernel_size=11,stride=4,padding=1, bias=False),
        nn.BatchNorm2d(96),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=3,stride=2),

        #卷积2
        nn.Conv2d(in_channels=96,out_channels=256,kernel_size=5,padding=2, bias=False),
        nn.BatchNorm2d(256),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=3,stride=2),

        #3个卷积连着的
        nn.Conv2d(256,384,kernel_size=3,padding=1, bias=False),
        nn.BatchNorm2d(384),
        nn.ReLU(inplace=True),

        nn.Conv2d(384,384,kernel_size=3,padding=1, bias=False),
        nn.BatchNorm2d(384),
        nn.ReLU(inplace=True),

        nn.Conv2d(384,256,kernel_size=3,padding=1, bias=False),
        nn.BatchNorm2d(256),
        nn.ReLU(inplace=True),

        nn.MaxPool2d(kernel_size=3,stride=2),


        #展平图像进入连接层
        nn.Flatten(),

        nn.Linear(6400,4096, bias=False),
        nn.BatchNorm1d(4096),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.5),

        nn.Linear(4096,4096, bias=False),
        nn.BatchNorm1d(4096),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.5),

        nn.Linear(4096,num_classes),
    )

#初始化模型参数
def init_kaiming_weights(model):
  for m in model.modules():
    if  isinstance(m,(nn.Linear,nn.Conv2d)):
      nn.init.kaiming_normal_(m.weight,mode='fan_out',nonlinearity='relu')
      if m.bias is not None:
        nn.init.zeros_(m.bias)
    if  isinstance(m,(nn.BatchNorm2d,nn.BatchNorm1d)):
      nn.init.ones_(m.weight)
      nn.init.zeros_(m.bias)
  
#参数分组优化器与预热余弦退火调度器
def optimizer_scheduler(model,lr,weight_decay,total_epochs,warmup_epochs):
  decay_params=[]
  no_decay_params=[]
  for name, p in model.named_parameters():
    if not p.requires_grad:
      continue
    if p.ndim<=1 or name.endswith('.bias'):
      no_decay_params.append(p)
    else:
      decay_params.append(p)
    #将参数分组

  optimizer=torch.optim.SGD([
    {'params':decay_params,'weight_decay':weight_decay},
    {'params':no_decay_params,'weight_decay':0.0},
  ],
  lr=lr,
  momentum=0.9,
  nesterov=True,
  )

  if warmup_epochs>0 and total_epochs>warmup_epochs:
    warmup=torch.optim.lr_scheduler.LinearLR(
      optimizer,start_factor=0.1,end_factor=1,total_iters=warmup_epochs
    )
    cosine=torch.optim.lr_scheduler.CosineAnnealingLR(
      optimizer,T_max=total_epochs-warmup_epochs,eta_min=1e-5
    )
    scheduler=torch.optim.lr_scheduler.SequentialLR(optimizer,[warmup,
          cosine],milestones=[warmup_epochs]
    )
  else:
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(
      optimizer,T_max=max(total_epochs,1),eta_min=1e-5
    )
  return optimizer,scheduler 

#在val集上面去测试一轮之后的准确率
@torch.no_grad()
def evaluate(model,val_loader,device):
  model.eval()
  top1_ok,top5_ok,total=0,0,0
  for x,y in val_loader:
    x=x.to(device,non_blocking=True)
    y=y.to(device,non_blocking=True)
    with torch.amp.autocast('cuda',enabled=(device.type=='cuda')):
         logits=model(x)
    _,top5_preds=logits.topk(5,dim=1,largest=True,sorted=True)
    top1_ok += (top5_preds[:,0]==y).sum().item()
    top5_ok += (top5_preds==y.unsqueeze(1)).any(dim=1).sum().item()
    total += y.size(0)
  return top1_ok/total,top5_ok/total

#主流程
def kaggle_alexnet_main():
  if not torch.cuda.is_available():
    raise RuntimeError('未检测到GPU')
  if not os.path.exists(train_dir):
    raise FileNotFoundError(f'为找到训练集数据地址')
  device=torch.device('cuda')
  n_gpus=torch.cuda.device_count()
  torch.backends.cudnn.benchmark=True #选择最快的卷积计算方式

  #1，加载数据












#小测试
m=alexnet_be_model()
print(m(torch.randn((2,3,224,224))).shape)
opt, sch = optimizer_scheduler(m, lr=0.05, weight_decay=5e-4, total_epochs=60, warmup_epochs=2)
for ep in range(1, 6):
    print(f'第 {ep} 轮 lr =', round(opt.param_groups[0]['lr'], 5))
    opt.step(); sch.step()








    
     








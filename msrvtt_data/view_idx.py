import torch


sim_loss = torch.load('sim_loss.pt')  # 或 .pth 文件

# 加载 tensor
tensor = torch.argmax(sim_loss,dim=0)
l=tensor.tolist()
count=[0]*24
for i in l:
    count[i]+=1
print(l,len(l),count)
import torch
import torch.nn.functional as F
import numpy as np
tensor=torch.tensor([[
    [1.0,2,3,4,5,6],
    [7,8,9,1,2,3],],[
    [4,5,6,7,8,9],
    [1,2,3,4,5,6],],[
    [7,8,9,1,2,3],
    [4,5,6,7,8,9],],[
    [1,2,3,4,5,6],
    [7,8,9,1,2,3],],[
    [4,5,6,7,8,9],
    [1,2,3,4,5,6],],[
    [7,8,9,1,2,3],
    [4,5,6,7,8,9]]
])
tensor=torch.tensor([
    [1.,2,3],
    [4,5,6]
])
max_indices = torch.argmax(tensor, dim=1)
print("max_indices",max_indices,tensor.shape)



tensor1=tensor[0::2]
tensor2=tensor[1::2]
print(tensor1)
print(tensor2)
diag1=torch.diagonal(tensor1)
diag2=torch.diagonal(tensor2)
print(diag1)
print(diag2)
n=2
diag=torch.stack([torch.diagonal(tensor[k::n])for k in range(n)])
# diag.dtype=np.float64
f=F.softmax(diag, dim=0)
print("diag",diag)
print("f",f)
print(f[0])
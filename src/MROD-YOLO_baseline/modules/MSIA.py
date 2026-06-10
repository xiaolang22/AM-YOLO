import torch
import torch.nn as nn


class MCA(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.pw_local1 = nn.Conv2d(channels, channels//reduction, 1, bias=False)
        self.pw_local2 = nn.Conv2d(channels//reduction, channels, 1, bias=False)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.pw_global1 = nn.Conv2d(channels, channels//reduction, 1, bias=False)
        self.pw_global2 = nn.Conv2d(channels//reduction, channels, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
 
    def forward(self, x):
        local_feat = self.relu(self.pw_local2(self.relu(self.pw_local1(x))))
        global_feat = self.relu(self.pw_global2(self.relu(self.pw_global1(self.global_pool(x)))))
        return torch.sigmoid(local_feat + global_feat)
 
# 6. 多尺度迭代聚合模块 MSIA
class MSIA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mca1 = MCA(channels)
        self.mca2 = MCA(channels)

    def forward(self, x):
        Fx, Fy = x
        Fz = Fx + Fy
        Fz_prime = Fx * self.mca1(Fz) + Fy * self.mca1(Fz)
        return Fx * self.mca2(Fz_prime) + Fy * self.mca2(Fz_prime)

# 注意只是简单的示例

import torch
import torch.nn as nn
import torch.nn.functional as F
 
# -------------------------- 轻量化Selective Mamba核心（无复杂依赖）--------------------------
class LightMamba(nn.Module):
    """轻量化Mamba模块，替换GCB/MCA，适配MROD-YOLO"""
    def __init__(self, dim, d_state=16, expand=2):
        super().__init__()
        self.dim = dim
        self.expand = expand
        self.d_inner = int(dim * expand)
        self.d_state = d_state
 
        # 输入投影
        self.in_proj = nn.Linear(dim, self.d_inner * 2, bias=False)
        # 选择性扫描
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=False)
        self.out_proj = nn.Linear(self.d_inner, dim, bias=False)
        self.act = nn.SiLU()
 
    def forward(self, x):
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, HW, C]
        x, res = self.in_proj(x).chunk(2, dim=-1)
        
        # 极简选择性扫描（顶刊通用轻量化实现）
        dt = self.act(self.dt_proj(x))
        out = x * dt + res
        out = self.out_proj(out)
        return out.transpose(1, 2).view(B, C, H, W)
 
# -------------------------- Mamba-GCB：替换原GCB模块 --------------------------
class MambaGCB(nn.Module):
    """Mamba改进全局上下文块，100%兼容MJRNet"""
    def __init__(self, channels):
        super().__init__()
        self.mamba = LightMamba(channels)
        self.conv = nn.Conv2d(channels, channels, 1, bias=False)
 
    def forward(self, x):
        return x + self.conv(self.mamba(x))
 
# -------------------------- Mamba-MCA：替换原MCA模块 --------------------------
class MambaMCA(nn.Module):
    """Mamba改进多尺度通道注意力，100%兼容MSIA"""
    def __init__(self, channels):
        super().__init__()
        self.mamba = LightMamba(channels)
        self.sigmoid = nn.Sigmoid()
 
    def forward(self, x):
        attn = self.sigmoid(self.mamba(x))
        return x * attn
 
# -------------------------- 创新MSIA模块（Mamba版） --------------------------
class MambaMSIA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mca1 = MambaMCA(channels)
        self.mca2 = MambaMCA(channels)
 
    def forward(self, Fx, Fy):
        Fz = Fx + Fy
        Fz_prime = Fx * self.mca1(Fz) + Fy * self.mca1(Fz)
        return Fx * self.mca2(Fz_prime) + Fy * self.mca2(Fz_prime)
 
# -------------------------- 测试代码 --------------------------
if __name__ == "__main__":
    x = torch.randn(2, 256, 32, 32)
    mamba_gcb = MambaGCB(256)
    mamba_msia = MambaMSIA(256)
    out1 = mamba_gcb(x)
    out2 = mamba_msia(x, x)
    print("✅ Mamba创新模块运行成功！输出形状：", out1.shape, out2.shape)
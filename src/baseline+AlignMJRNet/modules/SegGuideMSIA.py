import torch
import torch.nn as nn
import torch.nn.functional as F
 
# -------------------------- SAM-Lite轻量级分割分支（无大模型依赖）--------------------------
class SAMLite(nn.Module):
    """轻量化分割掩码生成，引导小目标特征提取"""
    def __init__(self, channels):
        super().__init__()
        self.decode = nn.Sequential(
            nn.Conv2d(channels, channels//2, 3, padding=1),
            nn.BatchNorm2d(channels//2),
            nn.ReLU(),
            nn.Conv2d(channels//2, 1, 1),
            nn.Sigmoid()
        )
 
    def forward(self, x):
        return self.decode(x)  # 输出目标掩码 [B,1,H,W]
 
# -------------------------- 分割引导版MSIA（顶刊创新核心） --------------------------
class SegGuideMSIA(nn.Module):
    """SAM分割引导的多尺度迭代聚合，直接替换原MSIA"""
    def __init__(self, channels):
        super().__init__()
        self.sam_lite = SAMLite(channels)
        # 沿用原MROD-YOLO MCA模块
        self.mca1 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1), nn.Sigmoid())
        self.mca2 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1), nn.Sigmoid())
 
    def forward(self, Fx, Fy):
        # 第一步：生成小目标分割掩码（核心创新）
        mask = self.sam_lite(Fx + Fy)
        # 第二步：掩码引导特征加权
        Fx_masked = Fx * mask
        Fy_masked = Fy * mask
        # 第三步：原MSIA迭代融合
        Fz = Fx_masked + Fy_masked
        Fz_prime = Fx_masked * self.mca1(Fz) + Fy_masked * self.mca1(Fz)
        return Fx_masked * self.mca2(Fz_prime) + Fy_masked * self.mca2(Fz_prime), mask
 
# -------------------------- 测试代码 --------------------------
if __name__ == "__main__":
    Fx = torch.randn(2, 256, 32, 32)
    Fy = torch.randn(2, 256, 32, 32)
    seg_msia = SegGuideMSIA(256)
    out, mask = seg_msia(Fx, Fy)
    print("✅ 分割引导创新模块运行成功！特征形状：", out.shape, "掩码形状：", mask.shape)
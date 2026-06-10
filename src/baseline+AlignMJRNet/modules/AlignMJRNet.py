import torch
import torch.nn as nn
import torch.nn.functional as F
 
# -------------------------- 轻量级可变形对齐模块（无额外标注）--------------------------
class DeformAlign(nn.Module):
    """RGB-IR跨模态空间对齐，自动修正偏移/错位"""
    def __init__(self, channels):
        super().__init__()
        # 偏移量预测
        self.offsets = nn.Conv2d(channels*2, 18, 3, padding=1, bias=False)
        # 对齐卷积
        self.aligned_conv = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
 
    def forward(self, f_rgb, f_ir):
        # 拼接双模态预测偏移量
        feat_cat = torch.cat([f_rgb, f_ir], dim=1)
        offsets = self.offsets(feat_cat)
        # 可变形卷积对齐IR特征到RGB空间
        aligned_ir = torch.ops.torchvision.deform_conv2d(
            f_ir, self.aligned_conv.weight, offsets, 
            padding=1, groups=1, dilation=1, deformable_groups=1
        )
        return f_rgb, aligned_ir
 
# -------------------------- 对齐增强版MJRNet（顶刊创新版） --------------------------
class AlignMJRNet(nn.Module):
    """带弱对齐自适应的MJRNet，直接替换原MJRNet"""
    def __init__(self, channels):
        super().__init__()
        self.align = DeformAlign(channels)
        # 沿用原MROD-YOLO GCB模块
        self.gcb_rgb = nn.Conv2d(channels, channels, 1, bias=False)
        self.gcb_ir = nn.Conv2d(channels, channels, 1, bias=False)
        self.conv_mask = nn.Conv2d(channels, channels, 1, bias=False)
        self.fuse_conv = nn.Conv2d(channels*2, channels, 1, bias=False)
 
    def forward(self, f_rgb, f_ir):
        # 第一步：模态对齐（核心创新）
        rgb_aligned, ir_aligned = self.align(f_rgb, f_ir)
        # 第二步：原MJRNet融合流程
        g_rgb = self.gcb_rgb(rgb_aligned)
        g_ir = self.gcb_ir(ir_aligned)
        mask_rgb = torch.sigmoid(self.conv_mask(rgb_aligned))
        mask_ir = torch.sigmoid(self.conv_mask(ir_aligned))
        fuse = torch.cat([g_rgb*mask_rgb, g_ir*mask_ir], dim=1)
        return self.fuse_conv(fuse)
 
# -------------------------- 测试代码 --------------------------
if __name__ == "__main__":
    f_rgb = torch.randn(2, 256, 32, 32)
    f_ir = torch.randn(2, 256, 32, 32)
    align_mjr = AlignMJRNet(256)
    out = align_mjr(f_rgb, f_ir)
    print("✅ 弱对齐自适应模块运行成功！输出形状：", out.shape)
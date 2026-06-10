import torch
import torch.nn as nn


class RFEM(nn.Module):
    def __init__(self, c1, c2):  # 仅保留c1(输入通道)、c2(输出通道)，删除k参数
        super().__init__()
        self.c1 = c1
        self.c2 = c2
 
        # 1. 输出通道适配（确保输入输出通道一致）
        self.conv_out = nn.Conv2d(c1, c2, 1, 1, 0, bias=False) if c1 != c2 else nn.Identity()
 
        # 2. 解耦深度卷积分支（固定5×5/7×7，匹配结构图）
        # 5×5深度卷积（padding=2保持尺寸）
        self.dw_conv5 = nn.Conv2d(
            c1, c1, kernel_size=5, stride=1, padding=2, groups=c1, bias=False
        )
        # 7×7深度卷积（padding=3保持尺寸）
        self.dw_conv7 = nn.Conv2d(
            c1, c1, kernel_size=7, stride=1, padding=3, groups=c1, bias=False
        )
 
        # 3. 1×1点卷积降维（通道降为c1//2）
        self.pw_conv5 = nn.Conv2d(c1, c1//2, 1, 1, 0, bias=False)
        self.pw_conv7 = nn.Conv2d(c1, c1//2, 1, 1, 0, bias=False)
 
        # 4. 空间注意力模块
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        # 输入=2*c1（avg_pool输出c1 + max_pool输出c1），输出=2（对应2个分支的注意力系数）
        self.attn_conv7 = nn.Conv2d(2*c1, 2, 7, 1, 3, bias=False)
        self.sigmoid = nn.Sigmoid()
 
        # 5. 融合卷积（将c1//2通道恢复为c1）
        self.fusion_conv = nn.Conv2d(c1//2, c1, 1, 1, 0, bias=False)
 
        # 权重初始化
        self._init_weights()
 
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if m.groups == m.in_channels:  # 深度卷积
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                else:  # 点卷积/普通卷积
                    nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
 
    def forward(self, x):
        # Step1: 深度卷积 + 点卷积降维
        u5 = self.pw_conv5(self.dw_conv5(x))  # (B, c1//2, H, W)
        u7 = self.pw_conv7(self.dw_conv7(x))  # (B, c1//2, H, W)
 
        # Step2: 拼接多尺度特征 + 通道池化
        u_cat = torch.cat([u5, u7], dim=1)    # (B, c1, H, W)
        avg_feat = self.avg_pool(u_cat)       # (B, c1, 1, 1)
        max_feat = self.max_pool(u_cat)       # (B, c1, 1, 1)
        pool_cat = torch.cat([avg_feat, max_feat], dim=1)  # (B, 2c1, 1, 1)
 
        # Step3: 生成空间注意力系数
        s = self.sigmoid(self.attn_conv7(pool_cat))  # (B, 2, 1, 1)
 
        # Step4: 注意力加权 + 特征融合
        s5 = s[:, 0:1, :, :].expand_as(u5)   # 对应5×5分支的注意力
        s7 = s[:, 1:2, :, :].expand_as(u7)   # 对应7×7分支的注意力
        u_weighted = u5 * s5 + u7 * s7       # (B, c1//2, H, W)
        sa = self.fusion_conv(u_weighted)    # (B, c1, H, W)
 
        # Step5: 输入特征与注意力特征相乘 + 适配输出通道
        out = x * sa
        out = self.conv_out(out)             # 确保输出通道=c2
        return out
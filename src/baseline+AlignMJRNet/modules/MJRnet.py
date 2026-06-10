import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalContextAttentionBlock(nn.Module):
    def __init__(self, in_channels, reduction: int = 16, eps: float = 1e-6):
        super().__init__()
        self.in_channels = in_channels
        self.eps = eps
 
        self.Wk = nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, padding=0, bias=False)
        self.Wv1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, stride=1, padding=0, bias=False)
        self.ln = nn.LayerNorm(in_channels // reduction, eps=eps)
        self.relu = nn.ReLU(inplace=True)
        self.Wv2 = nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
 
        self._init_weights()
 
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        residual = x
 
        # Step1: 计算空间位置注意力权重
        wk_x = self.Wk(x)  # [B,1,H,W]
        wk_x_flat = wk_x.flatten(2)  # [B,1,H*W]
        attn_weight = F.softmax(wk_x_flat, dim=-1)  # [B,1,H*W]
 
        # Step2: 聚合全局上下文特征
        x_flat = x.flatten(2)  # [B,C,H*W]
        context = torch.bmm(x_flat, attn_weight.transpose(1, 2))  # [B,C,1]
        context = context.unsqueeze(-1)  # [B,C,1,1]
 
        # Step3: 瓶颈变换
        bottleneck = self.Wv1(context)  # [B,C/reduction,1,1]
        bottleneck = self.ln(bottleneck.view(B, -1)).view_as(bottleneck)
        bottleneck = self.relu(bottleneck)
        bottleneck = self.Wv2(bottleneck)  # [B,C,1,1]
 


GCB = GlobalContextAttentionBlock


class MultimodalJointRepresentationNet(nn.Module):
    """
    多模态联合表示网络(MJRNet) - 对应论文3.1节
    :param in_channels: 单模态输入通道数（RGB/IR一致，如3/1，遥感中常为3）
    :param gcb_reduction: GCB模块的通道缩减率，默认16
    :param eps: LayerNorm防止除零的极小值
    """
    def __init__(self, in_channels: int, gcb_reduction: int = 16, eps: float = 1e-6):
        super().__init__()
        self.in_channels = in_channels
 
        # 1. 分别处理RGB/IR的GCB模块（论文公式1）
        self.gcb_rgb = GCB(in_channels, reduction=gcb_reduction, eps=eps)
        self.gcb_ir = GCB(in_channels, reduction=gcb_reduction, eps=eps)
 
        # 2. 掩码生成的1×1卷积（论文公式2，Conv1/Conv2）
        self.conv1_rgb_mask = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv2_ir_mask = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
 
        # 3. 加权后残差融合的3×3卷积（论文公式4，Conv3/Conv4）
        self.conv3_rgb_out = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv4_ir_out = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, bias=False)
 
        # 4. 通道拼接后最终融合的GCB模块（论文公式5，输入通道为2*in_channels）
        self.gcb_fusion = GCB(in_channels * 2, reduction=gcb_reduction, eps=eps)
 
        # 初始化所有卷积层参数
        self._init_weights()
 
    def _init_weights(self):
        """初始化除GCB外的卷积层，保证训练稳定性"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d) and m not in [self.gcb_rgb, self.gcb_ir, self.gcb_fusion]:
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
 
    def forward(self, x: list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """
        前向传播 - 严格遵循论文MJRNet流程
        :param x: [rgb_feat, ir_feat]
        :return: 双模态融合后的特征，shape=[B, 2C, H, W]
        """
        rgb_feat, ir_feat = x
        B, C, H, W = rgb_feat.shape
        # 校验输入维度一致性（RGB/IR必须同维度）
        assert ir_feat.shape == (B, C, H, W), "RGB和IR特征维度必须完全一致"
 
        # Step1: GCB分别处理RGB/IR特征（论文公式1）
        g_rgb = self.gcb_rgb(rgb_feat)  # [B,C,H,W]
        g_ir = self.gcb_ir(ir_feat)    # [B,C,H,W]
 
        # Step2: 掩码生成（论文公式2）- 1×1卷积生成模态专属掩码
        m_rgb = self.conv1_rgb_mask(rgb_feat)  # [B,C,H,W]
        m_ir = self.conv2_ir_mask(ir_feat)      # [B,C,H,W]
 
        # Step3: 掩码加权（论文公式3）- 按元素相乘
        rgb_weighted = g_rgb * m_rgb  # 等价于⊗，[B,C,H,W]
        ir_weighted = g_ir * m_ir      # 等价于⊗，[B,C,H,W]
 
        # Step4: 残差融合+3×3卷积（论文公式4）- 原始特征+加权特征，再卷积提取深层特征
        i_out1 = self.conv3_rgb_out(rgb_feat + rgb_weighted)  # [B,C,H,W]
        i_out2 = self.conv4_ir_out(ir_feat + ir_weighted)      # [B,C,H,W]
 
        # Step5: 通道维度拼接 + GCB最终融合（论文公式5）- ⊙为通道拼接，再经GCB调整通道权重
        feat_concat = torch.cat([i_out1, i_out2], dim=1)  # [B,2C,H,W]
        o_fusion = self.gcb_fusion(feat_concat)           # [B,2C,H,W]
 
        return o_fusion
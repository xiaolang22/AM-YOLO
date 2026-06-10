import torch
import torch.nn as nn
import torch.nn.functional as F


class LightMamba(nn.Module):
    """轻量化 Mamba（选择性扫描简化实现），用于替换 GCB / MCA 中的重型注意力。"""

    def __init__(self, dim, d_state=16, expand=2):
        super().__init__()
        self.dim = dim
        self.expand = expand
        self.d_inner = int(dim * expand)
        self.d_state = d_state

        # LayerNorm 在 dim=1 时会导致信息塌陷，IR 单通道分支需规避该问题
        self.use_channel_last_ln = dim > 1
        self.norm = nn.LayerNorm(dim) if self.use_channel_last_ln else nn.Identity()
        self.in_proj = nn.Linear(dim, self.d_inner * 2, bias=False)
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=False)
        self.out_proj = nn.Linear(self.d_inner, dim, bias=False)
        self.act = nn.SiLU()
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.in_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.dt_proj.weight, gain=0.5)
        nn.init.xavier_uniform_(self.out_proj.weight, gain=0.25)

    @staticmethod
    def _match_last_dim(x, target_dim):
        """兼容旧 checkpoint：将最后一维对齐到线性层期望维度。"""
        current_dim = x.shape[-1]
        if current_dim == target_dim:
            return x
        if current_dim > target_dim:
            return x[..., :target_dim]
        pad = x.new_zeros(*x.shape[:-1], target_dim - current_dim)
        return torch.cat([x, pad], dim=-1)

    def forward(self, x):
        B, C, H, W = x.shape
        # 兼容旧 checkpoint/旧构图对象：可能没有 use_channel_last_ln 属性
        use_channel_last_ln = getattr(self, "use_channel_last_ln", C > 1)
        if use_channel_last_ln:
            x = x.flatten(2).transpose(1, 2)  # [B, HW, C]
            norm = getattr(self, "norm", None)
            if isinstance(norm, nn.LayerNorm):
                expected = tuple(norm.normalized_shape)
                current = (x.shape[-1],)
                if expected == current:
                    x = norm(x)
                else:
                    # 兼容旧权重：norm 的 shape 与当前通道不一致时，动态按当前通道归一化
                    x = F.layer_norm(x, current)
            elif norm is not None:
                x = norm(x)
        else:
            # dim=1 时改为在 2D 形态下直接处理，避免 LayerNorm(1) 退化
            x = x.flatten(2).transpose(1, 2)  # [B, HW, 1]
        x = self._match_last_dim(x, self.in_proj.in_features)
        x, res = self.in_proj(x).chunk(2, dim=-1)

        dt = self.act(self.dt_proj(x))
        out = x * dt + res
        out = self.out_proj(out)
        out = self._match_last_dim(out, C)
        return out.transpose(1, 2).view(B, C, H, W)


class MambaGCB(nn.Module):
    """Mamba 全局上下文残差块，接口与 MJRNet 中 GCB 用法一致（仅 channels）。"""

    def __init__(self, channels, reduction=16, eps=None):
        super().__init__()
        # reduction / eps 保留以兼容旧 GCB(GlobalContextAttentionBlock) 调用签名
        self.mamba = LightMamba(channels)
        self.conv = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.xavier_uniform_(self.conv.weight, gain=0.1)

    @staticmethod
    def _match_channels_2d(x, target_c):
        """将 NCHW 的通道维对齐到 target_c（旧权重兼容）。"""
        c = x.shape[1]
        if c == target_c:
            return x
        if c > target_c:
            return x[:, :target_c]
        pad = x.new_zeros(x.shape[0], target_c - c, x.shape[2], x.shape[3])
        return torch.cat([x, pad], dim=1)

    def forward(self, x):
        residual = x
        expected_c = self.conv.in_channels
        x_aligned = self._match_channels_2d(x, expected_c)
        y = self.conv(self.mamba(x_aligned))
        y = self._match_channels_2d(y, residual.shape[1])
        return residual + y


class MambaMCA(nn.Module):
    """Mamba 通道注意力图；仅输出 attn，与 MSIA 中 Fx*attn+Fy*attn 组合，避免特征平方放大导致 NaN。"""

    def __init__(self, channels, reduction=4):
        super().__init__()
        self.mamba = LightMamba(channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.mamba(x))


GCB = MambaGCB
MCA = MambaMCA


class MambaMSIA(nn.Module):
    """Mamba 版 MSIA 核心（双 MCA 迭代）；neck 侧 MSIA 在通道对齐后调用本模块。"""

    def __init__(self, channels):
        super().__init__()
        self.mca1 = MambaMCA(channels)
        self.mca2 = MambaMCA(channels)

    def forward(self, Fx, Fy):
        Fz = Fx + Fy
        m1 = self.mca1(Fz)
        Fz_prime = Fx * m1 + Fy * m1
        m2 = self.mca2(Fz_prime)
        return Fx * m2 + Fy * m2


class MJRNet(nn.Module):
    """多模态联合表征网络 - 接收4ch(RGB3+IR1)输入"""

    def __init__(self, c1, c2, rgb_ch=3):
        super().__init__()
        ir_ch = c1 - rgb_ch
        self.rgb_ch = rgb_ch
        self.ir_ch = ir_ch

        self.gcb_rgb = GCB(rgb_ch)
        self.gcb_ir = GCB(ir_ch)
        self.conv1_rgb_mask = nn.Conv2d(rgb_ch, rgb_ch, 1, bias=False)
        self.conv2_ir_mask = nn.Conv2d(ir_ch, ir_ch, 1, bias=False)
        self.conv3_rgb_out = nn.Conv2d(rgb_ch, rgb_ch, 3, 1, 1, bias=False)
        self.conv4_ir_out = nn.Conv2d(ir_ch, ir_ch, 3, 1, 1, bias=False)
        self.gcb_fusion = GCB(c1)

    @staticmethod
    def _match_channels_2d(x, target_c):
        """将 NCHW 特征通道对齐到目标通道（旧 checkpoint 兼容）。"""
        c = x.shape[1]
        if c == target_c:
            return x
        if c > target_c:
            return x[:, :target_c]
        pad = x.new_zeros(x.shape[0], target_c - c, x.shape[2], x.shape[3])
        return torch.cat([x, pad], dim=1)

    def forward(self, x):
        # 兼容旧 checkpoint：按分支卷积真实期望通道动态切分，避免 rgb/ir 顺序或通道定义变化导致崩溃
        rgb_ch = self.conv1_rgb_mask.in_channels
        ir_ch = self.conv2_ir_mask.in_channels
        if rgb_ch + ir_ch != x.shape[1]:
            rgb_ch = min(self.rgb_ch, x.shape[1])
            ir_ch = x.shape[1] - rgb_ch
        rgb, ir = x[:, :rgb_ch], x[:, rgb_ch : rgb_ch + ir_ch]
        rgb_in = self._match_channels_2d(rgb, self.conv1_rgb_mask.in_channels)
        ir_in = self._match_channels_2d(ir, self.conv2_ir_mask.in_channels)
        g_rgb = self._match_channels_2d(self.gcb_rgb(rgb_in), rgb_in.shape[1])
        g_ir = self._match_channels_2d(self.gcb_ir(ir_in), ir_in.shape[1])
        m_rgb = self.conv1_rgb_mask(rgb_in)
        m_ir = self.conv2_ir_mask(ir_in)
        rgb_mix = self._match_channels_2d(rgb_in + g_rgb * m_rgb, self.conv3_rgb_out.in_channels)
        ir_mix = self._match_channels_2d(ir_in + g_ir * m_ir, self.conv4_ir_out.in_channels)
        i_out1 = self.conv3_rgb_out(rgb_mix)
        i_out2 = self.conv4_ir_out(ir_mix)
        fusion_in = torch.cat([i_out1, i_out2], dim=1)
        fusion_in = self._match_channels_2d(fusion_in, self.gcb_fusion.conv.in_channels)
        return self.gcb_fusion(fusion_in)


class RFEM(nn.Module):
    """感受野增强模块"""

    def __init__(self, c1, c2):
        super().__init__()
        self.conv_out = nn.Conv2d(c1, c2, 1, bias=False) if c1 != c2 else nn.Identity()
        self.dw_conv5 = nn.Conv2d(c1, c1, 5, 1, 2, groups=c1, bias=False)
        self.dw_conv7 = nn.Conv2d(c1, c1, 7, 1, 3, groups=c1, bias=False)
        self.pw_conv5 = nn.Conv2d(c1, c1 // 2, 1, bias=False)
        self.pw_conv7 = nn.Conv2d(c1, c1 // 2, 1, bias=False)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.attn_conv = nn.Conv2d(2 * c1, 2, 7, 1, 3, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.fusion_conv = nn.Conv2d(c1 // 2, c1, 1, bias=False)

    def forward(self, x):
        u5 = self.pw_conv5(self.dw_conv5(x))
        u7 = self.pw_conv7(self.dw_conv7(x))
        u_cat = torch.cat([u5, u7], dim=1)
        pool_cat = torch.cat([self.avg_pool(u_cat), self.max_pool(u_cat)], dim=1)
        s = self.sigmoid(self.attn_conv(pool_cat))
        u_w = u5 * s[:, 0:1] + u7 * s[:, 1:2]
        sa = self.fusion_conv(u_w)
        return self.conv_out(x * sa)


class MSIA(nn.Module):
    """多尺度迭代聚合模块 - 接收双输入列表 [Fx, Fy]；核心为 MambaMSIA。"""

    def __init__(self, c1_x, c1_y, c2):
        super().__init__()
        self.adapt_x = nn.Conv2d(c1_x, c2, 1, bias=False) if c1_x != c2 else nn.Identity()
        self.adapt_y = nn.Conv2d(c1_y, c2, 1, bias=False) if c1_y != c2 else nn.Identity()
        self.mamba_msia = MambaMSIA(c2)

    def forward(self, x):
        Fx, Fy = self.adapt_x(x[0]), self.adapt_y(x[1])
        return self.mamba_msia(Fx, Fy)

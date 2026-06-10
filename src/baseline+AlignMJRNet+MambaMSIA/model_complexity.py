"""
统计 exp002/best.pt 模型的参数量和 GFLOPs。
输入尺寸与训练一致：[1, 4, 640, 640]（RGB+IR 4通道）。
"""

import sys
sys.path.insert(0, "ultralytics")

import pickle
import types
import torch
import torch.nn as nn


# ── 旧版 MCA / MSIA（与 best.pt checkpoint 结构完全匹配）────────────────────────
class _LegacyMCA(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 1)
        self.pw_l1 = nn.Conv2d(channels, mid, 1, bias=False)
        self.pw_l2 = nn.Conv2d(mid, channels, 1, bias=False)
        self.gap    = nn.AdaptiveAvgPool2d(1)
        self.pw_g1  = nn.Conv2d(channels, mid, 1, bias=False)
        self.pw_g2  = nn.Conv2d(mid, channels, 1, bias=False)
        self.relu   = nn.ReLU(inplace=True)

    def forward(self, x):
        local_attn  = self.pw_l2(self.relu(self.pw_l1(x)))
        global_feat = self.gap(x)
        global_attn = self.pw_g2(self.relu(self.pw_g1(global_feat)))
        return torch.sigmoid(local_attn + global_attn)


class _LegacyMSIA(nn.Module):
    def __init__(self, c1_x, c1_y, c2):
        super().__init__()
        self.adapt_x = nn.Conv2d(c1_x, c2, 1, bias=False) if c1_x != c2 else nn.Identity()
        self.adapt_y = nn.Conv2d(c1_y, c2, 1, bias=False) if c1_y != c2 else nn.Identity()
        self.mca1 = _LegacyMCA(c2)
        self.mca2 = _LegacyMCA(c2)

    def forward(self, x):
        Fx, Fy = self.adapt_x(x[0]), self.adapt_y(x[1])
        Fz = Fx + Fy
        m1 = self.mca1(Fz)
        Fz_prime = Fx * m1 + Fy * m1
        m2 = self.mca2(Fz_prime)
        return Fx * m2 + Fy * m2


# ── pickle 注入 ───────────────────────────────────────────────────────────────
import ultralytics.nn.tasks as _tasks_module

class _LegacyUnpickler(pickle.Unpickler):
    _remap = {
        ("ultralytics.nn.modules.mrod", "MCA"):  _LegacyMCA,
        ("ultralytics.nn.modules.mrod", "MSIA"): _LegacyMSIA,
    }
    def find_class(self, module, name):
        cls = self._remap.get((module, name))
        if cls is not None:
            return cls
        return super().find_class(module, name)

_legacy_pickle = types.ModuleType("_legacy_pickle")
_legacy_pickle.Unpickler = _LegacyUnpickler
for _attr in ["load", "loads", "dump", "dumps", "PicklingError", "UnpicklingError"]:
    setattr(_legacy_pickle, _attr, getattr(pickle, _attr))

_orig_torch_load = _tasks_module.torch_load
def _patched_torch_load(f, *args, **kwargs):
    kwargs.setdefault("pickle_module", _legacy_pickle)
    return _orig_torch_load(f, *args, **kwargs)
_tasks_module.torch_load = _patched_torch_load
# ─────────────────────────────────────────────────────────────────────────────

from ultralytics import YOLO

BEST_PT = "ultralytics/runs/detect/runs/mrod-yolo/exp002/weights/best.pt"
IMGSZ   = 640
DEVICE  = "cuda:0" if torch.cuda.is_available() else "cpu"


def count_parameters(model: nn.Module):
    total  = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def compute_flops(model: nn.Module, input_shape=(1, 4, 640, 640), device="cpu"):
    """用 thop 或 fvcore 计算 GFLOPs，自动回退。"""
    dummy = torch.zeros(input_shape, device=device)

    # 优先尝试 thop
    try:
        from thop import profile, clever_format
        macs, params = profile(model, inputs=(dummy,), verbose=False)
        gflops = macs * 2 / 1e9          # MACs → FLOPs
        return gflops, "thop"
    except Exception as e_thop:
        pass

    # 回退到 fvcore
    try:
        from fvcore.nn import FlopCountAnalysis
        flops = FlopCountAnalysis(model, dummy)
        flops.unsupported_ops_warnings(False)
        flops.uncalled_modules_warnings(False)
        gflops = flops.total() / 1e9
        return gflops, "fvcore"
    except Exception as e_fvcore:
        return None, f"thop 和 fvcore 均不可用，请安装其中一个:\n  pip install thop\n  pip install fvcore"


def main():
    device = torch.device(DEVICE)
    print(f"加载权重: {BEST_PT}")
    yolo = YOLO(BEST_PT)
    model = yolo.model.to(device).eval()

    total, trainable = count_parameters(model)
    print(f"\n{'='*45}")
    print(f"  总参数量    : {total/1e6:.2f} M")
    print(f"  可训练参数量: {trainable/1e6:.2f} M")

    gflops, backend = compute_flops(model, input_shape=(1, 4, IMGSZ, IMGSZ), device=DEVICE)
    if gflops is not None:
        print(f"  GFLOPs      : {gflops:.2f} G  (backend: {backend})")
    else:
        print(f"  GFLOPs      : 计算失败 — {backend}")
    print(f"{'='*45}\n")


if __name__ == "__main__":
    main()

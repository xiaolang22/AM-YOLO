"""
统计 baseline2.0_rgb_only_mambaMSIA 模型的参数量（M）和 GFLOPs（G）
"""

import sys
sys.path.insert(0, "ultralytics")

import torch
from ultralytics import YOLO

BEST_PT = "results/best(4).pt"
IMGSZ   = 640
DEVICE  = "cuda:0" if torch.cuda.is_available() else "cpu"


def main():
    model = YOLO(BEST_PT)
    nn_model = model.model.to(DEVICE)
    nn_model.eval()

    # ── 参数量 ──────────────────────────────────────────────────────────────────
    total_params = sum(p.numel() for p in nn_model.parameters())
    trainable_params = sum(p.numel() for p in nn_model.parameters() if p.requires_grad)
    print(f"总参数量:      {total_params / 1e6:.2f} M")
    print(f"可训练参数量:  {trainable_params / 1e6:.2f} M")

    # ── GFLOPs ──────────────────────────────────────────────────────────────────
    try:
        from thop import profile, clever_format
        dummy = torch.zeros(1, 3, IMGSZ, IMGSZ).to(DEVICE)
        macs, _ = profile(nn_model, inputs=(dummy,), verbose=False)
        flops_g = macs * 2 / 1e9  # MACs -> FLOPs, 转换为 G
        print(f"GFLOPs:        {flops_g:.2f} G")
    except ImportError:
        print("未安装 thop，尝试使用 ultralytics 内置方法...")
        try:
            from ultralytics.utils.torch_utils import get_flops
            dummy = torch.zeros(1, 3, IMGSZ, IMGSZ).to(DEVICE)
            flops_g = get_flops(nn_model, imgsz=IMGSZ)
            print(f"GFLOPs:        {flops_g:.2f} G")
        except Exception as e:
            print(f"GFLOPs 计算失败: {e}")


if __name__ == "__main__":
    main()

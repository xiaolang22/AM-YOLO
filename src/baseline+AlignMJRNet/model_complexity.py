"""
统计 baseline2.0+AlignMJRNet 模型的参数量和 GFLOPs
输入为 4 通道 (RGB 3ch + IR 1ch)，分辨率 640x640
"""

import sys
sys.path.insert(0, "ultralytics")

import torch
from ultralytics import YOLO

BEST_PT = "D:/workspace/cv/RGB-T-DroneVehicle/baseline2.0+AlignMJRNet/results/best(2).pt"
IMGSZ   = 640
DEVICE  = "cuda:0" if torch.cuda.is_available() else "cpu"


def count_params(model):
    total  = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def calc_flops_thop(model, input_tensor):
    try:
        from thop import profile, clever_format
        macs, params = profile(model, inputs=(input_tensor,), verbose=False)
        flops = macs * 2  # MACs -> FLOPs
        macs_str, params_str = clever_format([macs, params], "%.3f")
        flops_str, _ = clever_format([flops, params], "%.3f")
        return macs_str, flops_str, params_str
    except ImportError:
        return None, None, None


def calc_flops_fvcore(model, input_tensor):
    try:
        from fvcore.nn import FlopCountAnalysis, parameter_count_table
        flops_analyzer = FlopCountAnalysis(model, input_tensor)
        flops_analyzer.unsupported_ops_warnings(False)
        flops_analyzer.uncalled_modules_warnings(False)
        total_flops = flops_analyzer.total()
        return total_flops
    except ImportError:
        return None


def main():
    print(f"加载权重: {BEST_PT}")
    yolo = YOLO(BEST_PT)
    model = yolo.model.to(DEVICE)
    model.eval()

    # 参数量
    total_params, trainable_params = count_params(model)
    print(f"\n{'='*50}")
    print(f"模型参数量统计")
    print(f"{'='*50}")
    print(f"  总参数量:      {total_params:,}  ({total_params/1e6:.2f} M)")
    print(f"  可训练参数量:  {trainable_params:,}  ({trainable_params/1e6:.2f} M)")

    # 构造 4 通道输入
    dummy_input = torch.zeros(1, 4, IMGSZ, IMGSZ).to(DEVICE)

    print(f"\n{'='*50}")
    print(f"GFLOPs 统计 (输入: 1x4x{IMGSZ}x{IMGSZ})")
    print(f"{'='*50}")

    # 方法1: thop
    macs_str, flops_str, params_str = calc_flops_thop(model, dummy_input)
    if macs_str is not None:
        print(f"  [thop]  MACs: {macs_str}  |  FLOPs: {flops_str}  |  Params: {params_str}")
    else:
        print("  [thop]  未安装，跳过 (pip install thop)")

    # 方法2: fvcore
    total_flops = calc_flops_fvcore(model, dummy_input)
    if total_flops is not None:
        print(f"  [fvcore] FLOPs: {total_flops/1e9:.2f} G  ({total_flops:,})")
    else:
        print("  [fvcore] 未安装，跳过 (pip install fvcore)")

    # 方法3: ultralytics 内置
    try:
        from ultralytics.utils.torch_utils import get_flops
        gflops = get_flops(model, imgsz=IMGSZ)
        print(f"  [ultralytics] GFLOPs: {gflops:.2f} G")
    except Exception as e:
        print(f"  [ultralytics] 失败: {e}")

    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()

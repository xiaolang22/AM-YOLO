import sys
sys.path.insert(0, "ultralytics")

import torch
from copy import deepcopy
from ultralytics import YOLO

MODEL_YAML = "D:/workspace/cv/RGB-T-DroneVehicle/baseline2.0+MambaMSIA/ultralytics/ultralytics/cfg/models/baseline2.0_mambaMSIA.yaml"
IMGSZ = 640

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def count_flops_thop(model, imgsz):
    """
    直接用全尺寸输入跑 thop，避免 ultralytics get_flops 的 stride 缩放逻辑。
    该缩放对含 Linear(HW, C) 的 Mamba 模块会产生二次放大误差。
    """
    try:
        import thop
        device = next(model.parameters()).device
        p = next(model.parameters())
        in_ch = p.shape[1]  # 从第一层权重推断输入通道数
        dummy = torch.zeros(1, in_ch, imgsz, imgsz, device=device)
        macs, _ = thop.profile(deepcopy(model), inputs=(dummy,), verbose=False)
        gflops = macs / 1e9 * 2
        return gflops
    except Exception as e:
        return str(e)

if __name__ == "__main__":
    print("加载模型...")
    yolo = YOLO(MODEL_YAML)
    net = yolo.model
    net.eval()

    total, trainable = count_params(net)
    print(f"\n总参数量:      {total / 1e6:.2f} M")
    print(f"可训练参数量:  {trainable / 1e6:.2f} M")

    print(f"\n计算 GFLOPs（直接用 {IMGSZ}×{IMGSZ} 全尺寸输入，绕过 stride 缩放）...")
    result = count_flops_thop(net, IMGSZ)
    if isinstance(result, float):
        print(f"GFLOPs: {result:.2f} G")
    else:
        print(f"thop 失败: {result}")
        print("回退到 ultralytics 内置 info()（注意：结果可能因 stride 缩放偏高）...")
        yolo.info(detailed=False, verbose=True)

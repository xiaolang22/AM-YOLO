import sys
sys.path.insert(0, "ultralytics")

import torch
from ultralytics import YOLO

MODEL_YAML = "D:/workspace/cv/RGB-T-DroneVehicle/MROD-YOLO_baseline3.0/ultralytics/ultralytics/cfg/models/baseline2.0.yaml"
IMGSZ = 640

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def count_flops(model, imgsz=640):
    try:
        from thop import profile
        device = next(model.parameters()).device
        dummy = torch.zeros(1, 4, imgsz, imgsz).to(device)
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
        return flops * 2  # thop 返回 MACs，乘2得 FLOPs
    except ImportError:
        return None

if __name__ == "__main__":
    yolo = YOLO(MODEL_YAML)
    net = yolo.model
    net.eval()

    total, trainable = count_params(net)
    print(f"总参数量:     {total / 1e6:.2f} M")
    print(f"可训练参数量: {trainable / 1e6:.2f} M")

    flops = count_flops(net, IMGSZ)
    if flops is not None:
        print(f"GFLOPs:       {flops / 1e9:.2f} G")
    else:
        # 回退：使用 ultralytics 内置 info
        print("未安装 thop，尝试使用 ultralytics 内置 info()...")
        yolo.info(verbose=True)

"""
查看模型参数量（M）和 GFLOPs（G）
复用 val_IR_only.py 中的路径配置和模型加载方式
"""

import sys
sys.path.insert(0, "ultralytics")

import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import model_info

BEST_PT = "D:/workspace/cv/RGB-T-DroneVehicle/complete_single_IR/exp_IR_only/weights/best.pt"
IMGSZ   = 640
DEVICE  = "cuda:0" if torch.cuda.is_available() else "cpu"

def main():
    model = YOLO(BEST_PT)
    nn_model = model.model.to(DEVICE)
    nn_model.eval()

    # model_info 返回 (layers, params, gradients, flops)
    # verbose=True 会打印详细信息，detailed=False 只打印汇总行
    n_layers, n_params, n_grads, flops = model_info(nn_model, imgsz=IMGSZ, detailed=False, verbose=True)

    print(f"\n{'='*45}")
    print(f"  总参数量 : {n_params / 1e6:.2f} M")
    print(f"  GFLOPs   : {flops:.2f} G")
    print(f"{'='*45}")

if __name__ == "__main__":
    main()

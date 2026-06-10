import sys
sys.path.insert(0, "ultralytics")
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("D:/workspace/cv/RGB-T-DroneVehicle/complete_single_IR/ultralytics/ultralytics/cfg/models/baseline2.0_IR_only.yaml")
    model.train(
        data="D:/workspace/cv/RGB-T-DroneVehicle/DroneVehicle_mini/DroneVehicle_mini_IR_only.yaml",
        epochs=200,
        batch=8,
        imgsz=640,
        device=0,
        workers=4,
        pretrained=False,
        patience=100,
        seed=42,
        deterministic=False,
        amp=False,
        optimizer="SGD",
        lr0=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5,
        project="runs/mrod-yolo",
        name="exp_IR_only",
        exist_ok=True,
        plots=False,
    )

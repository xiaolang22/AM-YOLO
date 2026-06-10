import sys
sys.path.insert(0, "ultralytics")
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("/root/autodl-tmp/.autodl/MROD-YOLO-DroneVehicle_baseline1.0/ultralytics/ultralytics/cfg/models/mrod-yolo.yaml")
    model.train(
        data="/root/autodl-tmp/DroneVehicle_mini/DroneVehicle_mini.yaml",
        epochs=200,
        batch=8,
        imgsz=640,
        device=0,
        workers=16,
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
        name="exp003",
        exist_ok=True,
        plots=False,
    )
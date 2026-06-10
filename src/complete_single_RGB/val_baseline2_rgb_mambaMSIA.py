"""
baseline2.0_rgb_only_mambaMSIA best.pt 在测试集上的验证脚本

模型：baseline2.0_rgb_only_mambaMSIA.yaml（3通道RGB输入）
权重：results/best(4).pt
数据：DroneVehicle_mini_rgb_only.yaml（test split）

说明：标准 img2label_paths 将 images/test/rgb -> labels/test/rgb，
但实际标签在 labels/test/label，因此使用 RGBOnlyDataset 复用
RGBTDataset 的 label_suffix 路径逻辑，同时只输出 3 通道 RGB。
"""

import sys
sys.path.insert(0, "ultralytics")

from pathlib import Path
import torch

from ultralytics import YOLO
from ultralytics.data.dataset_rgbt import RGBOnlyDataset
from ultralytics.data import build_dataloader
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import LOGGER
from ultralytics.cfg import get_cfg

# ── 路径配置 ──────────────────────────────────────────────────────────────────
BEST_PT   = "results/best(4).pt"
DATA_YAML = "D:/workspace/cv/RGB-T-DroneVehicle/DroneVehicle_mini/DroneVehicle_mini_rgb_only.yaml"
IMGSZ     = 640
BATCH     = 8
DEVICE    = "cuda:0" if torch.cuda.is_available() else "cpu"
SPLIT     = "test"
SAVE_DIR  = Path("results/val_baseline2_rgb_mambaMSIA")
# ─────────────────────────────────────────────────────────────────────────────


def build_rgb_test_loader(data: dict, imgsz: int, batch: int, stride: int):
    """用 RGBOnlyDataset 构建测试集 dataloader，正确解析 label_suffix"""
    dataset = RGBOnlyDataset(
        img_path=data[SPLIT],
        imgsz=imgsz,
        batch_size=batch,
        augment=False,
        hyp=get_cfg(),
        rect=True,
        cache=None,
        single_cls=False,
        stride=stride,
        pad=0.5,
        prefix="test: ",
        task="detect",
        classes=None,
        data=data,
        fraction=1.0,
    )
    return build_dataloader(dataset, batch, workers=4, shuffle=False, rank=-1)


def main():
    LOGGER.info(f"加载权重: {BEST_PT}")
    model = YOLO(BEST_PT)
    model.model.eval()

    # 解析数据集配置
    data = check_det_dataset(DATA_YAML)
    LOGGER.info(f"数据集: {DATA_YAML}  split={SPLIT}  path={data.get(SPLIT)}")

    stride = int(model.model.stride.max())

    # 构建 RGB 测试 dataloader
    test_loader = build_rgb_test_loader(data, IMGSZ, BATCH, stride)
    LOGGER.info(f"测试集样本数: {len(test_loader.dataset)}")

    # 构建 validator，注入已有 dataloader
    validator = DetectionValidator(
        dataloader=test_loader,
        save_dir=SAVE_DIR,
        args=dict(
            data=DATA_YAML,
            imgsz=IMGSZ,
            batch=BATCH,
            device=DEVICE,
            split=SPLIT,
            conf=0.001,
            iou=0.7,
            half=False,
            plots=True,
            save_json=False,
            verbose=True,
        ),
    )
    validator.data = data
    validator.device = torch.device(DEVICE)
    validator.training = False

    # 将模型移到目标设备
    nn_model = model.model.to(validator.device)
    nn_model.eval()

    # 执行验证
    LOGGER.info("开始在测试集上验证 baseline2.0_rgb_only_mambaMSIA ...")
    metrics = validator(model=Path(BEST_PT))

    # 打印结果
    LOGGER.info("\n========== baseline2.0_rgb_only_mambaMSIA 测试集验证结果 ==========")
    for k, v in metrics.items():
        LOGGER.info(f"  {k}: {v:.5f}" if isinstance(v, float) else f"  {k}: {v}")
    LOGGER.info(f"结果保存至: {SAVE_DIR}")


if __name__ == "__main__":
    main()

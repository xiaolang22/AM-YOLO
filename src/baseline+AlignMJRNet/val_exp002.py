"""
exp002 best.pt 在测试集上的验证脚本

问题根因：DetectionValidator.build_dataset() 未检查 rgbt 标志，
直接调用 build_yolo_dataset() 加载 3 通道图像，而模型期望 4 通道输入。
修复方式：手动构建 RGBTDataset dataloader，绕过 validator 内部的 build_dataset。
"""

import sys
sys.path.insert(0, "ultralytics")

from pathlib import Path
import torch

from ultralytics import YOLO
from ultralytics.data.dataset_rgbt import RGBTDataset
from ultralytics.data import build_dataloader
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import LOGGER
from ultralytics.cfg import get_cfg

# ── 路径配置 ──────────────────────────────────────────────────────────────────
BEST_PT   = "ultralytics/runs/detect/runs/mrod-yolo/exp002/weights/best.pt"
DATA_YAML = "D:/workspace/cv/RGB-T-DroneVehicle/DroneVehicle_mini/DroneVehicle_mini.yaml"
IMGSZ     = 640
BATCH     = 8
DEVICE    = "cuda:0" if torch.cuda.is_available() else "cpu"
SPLIT     = "test"   # 在测试集上验证
# ─────────────────────────────────────────────────────────────────────────────


def build_rgbt_test_loader(data: dict, imgsz: int, batch: int, stride: int):
    """用 RGBTDataset 构建测试集 dataloader"""
    dataset = RGBTDataset(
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

    # 获取模型 stride
    stride = int(model.model.stride.max())

    # 构建 RGBT 测试 dataloader
    test_loader = build_rgbt_test_loader(data, IMGSZ, BATCH, stride)
    LOGGER.info(f"测试集样本数: {len(test_loader.dataset)}")

    # 构建 validator，注入已有 dataloader
    save_dir = Path("ultralytics/runs/detect/runs/mrod-yolo/exp002/test_eval")
    validator = DetectionValidator(
        dataloader=test_loader,
        save_dir=save_dir,
        args=dict(
            data=DATA_YAML,
            imgsz=IMGSZ,
            batch=BATCH,
            device=DEVICE,
            split=SPLIT,
            conf=0.001,
            iou=0.7,
            half=False,
            plots=False,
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
    LOGGER.info("开始在测试集上验证 exp002/best.pt ...")
    metrics = validator(model=Path(BEST_PT))

    # 打印结果
    LOGGER.info("\n========== exp002 测试集验证结果 ==========")
    for k, v in metrics.items():
        LOGGER.info(f"  {k}: {v:.5f}" if isinstance(v, float) else f"  {k}: {v}")
    LOGGER.info(f"结果保存至: {save_dir}")


if __name__ == "__main__":
    main()

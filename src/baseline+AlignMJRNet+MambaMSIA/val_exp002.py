"""
exp002 best.pt 在测试集上的验证脚本

问题根因：
  1. best.pt 用旧版 MCA（卷积结构）和旧版 MSIA（直接含 mca1/mca2）训练，
     当前代码已重构为 MambaMCA（Mamba 结构）和新版 MSIA（含 mamba_msia 子模块），
     结构不兼容导致反序列化和 forward 均失败。
  2. DetectionValidator.__call__ 内部会重建 3 通道 dataloader，绕过 RGBT loader。

修复方式（不改任何核心代码）：
  1. 在脚本里定义与 checkpoint 完全匹配的旧版 MCA / MSIA，
     通过 pickle_module 注入，让 PyTorch 反序列化时用旧结构重建模型。
  2. 手写推理循环，只借用 validator 的 metrics 工具方法，不调用 __call__。
"""

import sys
sys.path.insert(0, "ultralytics")

# ── 旧版 MCA / MSIA 定义（与 best.pt checkpoint 结构完全匹配）────────────────
import pickle
import types
import torch
import torch.nn as nn
import torch.nn.functional as F


class _LegacyMCA(nn.Module):
    """旧版 MCA：双路卷积通道注意力（pw_l1/pw_l2 局部路 + pw_g1/pw_g2 全局路）。"""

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
    """旧版 MSIA：adapt_x/adapt_y 通道对齐 + 直接 mca1/mca2 迭代融合。"""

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


# ── pickle_module 注入：将 checkpoint 中的 MCA/MSIA 映射到旧版实现 ─────────────
import ultralytics.nn.modules.mrod as _mrod_module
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

from pathlib import Path
from tqdm import tqdm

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
SPLIT     = "test"
# ─────────────────────────────────────────────────────────────────────────────


def build_rgbt_loader(data: dict, imgsz: int, batch: int, stride: int):
    """构建 4 通道 (RGB+IR) 测试集 dataloader。"""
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
        prefix=f"{SPLIT}: ",
        task="detect",
        classes=None,
        data=data,
        fraction=1.0,
    )
    return build_dataloader(dataset, batch, workers=4, shuffle=False, rank=-1)


def main():
    device = torch.device(DEVICE)

    LOGGER.info(f"加载权重: {BEST_PT}")
    yolo = YOLO(BEST_PT)
    nn_model = yolo.model.to(device).eval()

    data = check_det_dataset(DATA_YAML)
    LOGGER.info(f"数据集: {DATA_YAML}  split={SPLIT}  path={data.get(SPLIT)}")

    stride = int(nn_model.stride.max())
    loader = build_rgbt_loader(data, IMGSZ, BATCH, stride)
    LOGGER.info(f"测试集样本数: {len(loader.dataset)}")

    save_dir = Path("ultralytics/runs/detect/runs/mrod-yolo/exp002/test_eval")
    save_dir.mkdir(parents=True, exist_ok=True)

    # 只借用 validator 的 metrics 工具，不调用 __call__
    validator = DetectionValidator(
        dataloader=loader,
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
    validator.device = device
    validator.training = False

    validator.init_metrics(nn_model)

    LOGGER.info("开始在测试集上验证 exp002/best.pt ...")
    with torch.no_grad():
        for batch in tqdm(loader, desc="验证中"):
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device, non_blocking=True)
            # img shape: [B, 4, H, W]，前3通道 RGB，第4通道 IR，统一归一化
            batch["img"] = batch["img"].float() / 255.0

            preds = nn_model(batch["img"])
            preds = validator.postprocess(preds)
            validator.update_metrics(preds, batch)

    validator.finalize_metrics()
    stats = validator.get_stats()
    validator.print_results()

    LOGGER.info("\n========== exp002 测试集验证结果 ==========")
    for k, v in stats.items():
        LOGGER.info(f"  {k}: {v:.5f}" if isinstance(v, float) else f"  {k}: {v}")
    LOGGER.info(f"结果保存至: {save_dir}")


if __name__ == "__main__":
    main()

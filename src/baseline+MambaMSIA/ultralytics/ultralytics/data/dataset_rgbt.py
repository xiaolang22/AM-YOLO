import math
import os
from pathlib import Path

import cv2
import numpy as np

from .dataset import YOLODataset
from .utils import get_hash, img2label_paths, load_dataset_cache_file, save_dataset_cache_file, HELP_URL

DATASET_CACHE_VERSION = "1.0.3"


class RGBTDataset(YOLODataset):
    """RGBT双模态数据集 - 加载RGB+IR图像拼接为4通道"""

    def __init__(self, *args, data=None, **kwargs):
        self.rgb_suffix = data.get("rgb_suffix", "rgb")
        self.ir_suffix = data.get("ir_suffix", "ir")
        self.label_suffix = data.get("label_suffix", "label")
        super().__init__(*args, data=data, **kwargs)

    def get_img_files(self, img_path):
        if isinstance(img_path, str):
            img_path = Path(img_path)
        rgb_path = img_path / self.rgb_suffix
        if not rgb_path.exists():
            rgb_path = img_path
        return super().get_img_files(str(rgb_path))

    def _get_ir_path(self, rgb_path):
        return rgb_path.replace(
            f"{os.sep}{self.rgb_suffix}{os.sep}",
            f"{os.sep}{self.ir_suffix}{os.sep}",
        )

    def _rgbt_label_paths(self, im_files):
        sa = f"{os.sep}images{os.sep}"
        sb = f"{os.sep}labels{os.sep}"
        result = []
        for f in im_files:
            p = sb.join(f.rsplit(sa, 1))
            p = p.replace(
                f"{os.sep}{self.rgb_suffix}{os.sep}",
                f"{os.sep}{self.label_suffix}{os.sep}",
            )
            result.append(p.rsplit(".", 1)[0] + ".txt")
        return result

    def get_labels(self):
        self.label_files = self._rgbt_label_paths(self.im_files)
        cache_path = Path(self.label_files[0]).parent.with_suffix(".cache")
        try:
            cache, exists = load_dataset_cache_file(cache_path), True
            assert cache["version"] == DATASET_CACHE_VERSION
            assert cache["hash"] == get_hash(self.label_files + self.im_files)
        except (FileNotFoundError, AssertionError, AttributeError, ModuleNotFoundError):
            cache, exists = self.cache_labels(cache_path), False

        from ultralytics.utils import LOCAL_RANK, TQDM
        nf, nm, ne, nc, n = cache.pop("results")
        if exists and LOCAL_RANK in {-1, 0}:
            d = f"Scanning {cache_path}... {nf} images, {nm + ne} backgrounds, {nc} corrupt"
            TQDM(None, desc=self.prefix + d, total=n, initial=n)
        if cache.get("msgs"):
            from ultralytics.utils import LOGGER
            LOGGER.info("\n".join(cache["msgs"]))
        labels = cache["labels"]
        if not labels:
            from ultralytics.utils import LOGGER
            LOGGER.warning(f"{self.prefix}No labels found in {cache_path}, training may not work correctly. {HELP_URL}")
            labels = [{"im_file": f, "shape": (640, 640), "cls": np.zeros((0, 1), dtype=np.float32),
                        "bboxes": np.zeros((0, 4), dtype=np.float32), "segments": [], "keypoints": None,
                        "normalized": True, "bbox_format": "xywh"} for f in self.im_files]
        self.im_files = [lb["im_file"] for lb in labels]
        return labels

    def load_image(self, i, rect_mode=True):
        im, f = self.ims[i], self.im_files[i]
        if im is None:
            from ultralytics.utils.patches import imread
            rgb = imread(f, cv2.IMREAD_COLOR)
            if rgb is None:
                raise FileNotFoundError(f"RGB image not found: {f}")
            ir_path = self._get_ir_path(f)
            ir = imread(ir_path, cv2.IMREAD_GRAYSCALE)
            if ir is None:
                raise FileNotFoundError(f"IR image not found: {ir_path}")
            if ir.ndim == 2:
                ir = ir[..., None]
            im = np.concatenate([rgb, ir], axis=2)

            h0, w0 = im.shape[:2]
            if rect_mode:
                r = self.imgsz / max(h0, w0)
                if r != 1:
                    w, h = min(math.ceil(w0 * r), self.imgsz), min(math.ceil(h0 * r), self.imgsz)
                    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
            elif not (h0 == w0 == self.imgsz):
                im = cv2.resize(im, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)

            if self.augment:
                self.ims[i], self.im_hw0[i], self.im_hw[i] = im, (h0, w0), im.shape[:2]
                self.buffer.append(i)
                if 1 < len(self.buffer) >= self.max_buffer_length:
                    j = self.buffer.pop(0)
                    if self.cache != "ram":
                        self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None

            return im, (h0, w0), im.shape[:2]

        return self.ims[i], self.im_hw0[i], self.im_hw[i]

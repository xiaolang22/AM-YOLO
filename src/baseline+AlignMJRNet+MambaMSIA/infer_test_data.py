"""
Inference + visualization for test_data/.
Left 3x3 grid: input RGB images.
Right 3x3 grid: detection results with boxes, labels, and per-image inference time.
Top bar: model params (M) and GFLOPs.
"""

import sys
sys.path.insert(0, "ultralytics")

# -- Legacy MCA / MSIA pickle injection (matches exp002/best.pt checkpoint) ---
import pickle
import types
import torch
import torch.nn as nn


class _LegacyMCA(nn.Module):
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


import ultralytics.nn.tasks as _tasks_module


class _LegacyUnpickler(pickle.Unpickler):
    _remap = {
        ("ultralytics.nn.modules.mrod", "MCA"):  _LegacyMCA,
        ("ultralytics.nn.modules.mrod", "MSIA"): _LegacyMSIA,
    }
    def find_class(self, module, name):
        cls = self._remap.get((module, name))
        return cls if cls is not None else super().find_class(module, name)


_legacy_pickle = types.ModuleType("_legacy_pickle")
_legacy_pickle.Unpickler = _LegacyUnpickler
for _a in ["load", "loads", "dump", "dumps", "PicklingError", "UnpicklingError"]:
    setattr(_legacy_pickle, _a, getattr(pickle, _a))

_orig_torch_load = _tasks_module.torch_load
def _patched_torch_load(f, *args, **kwargs):
    kwargs.setdefault("pickle_module", _legacy_pickle)
    return _orig_torch_load(f, *args, **kwargs)
_tasks_module.torch_load = _patched_torch_load
# -----------------------------------------------------------------------------

import time
import cv2
import numpy as np
from pathlib import Path
import tkinter as tk
from PIL import Image, ImageTk

from ultralytics import YOLO

# -- Config -------------------------------------------------------------------
BEST_PT  = "ultralytics/runs/detect/runs/mrod-yolo/exp002/weights/best.pt"
TEST_RGB = Path("test_data/rgb")
TEST_IR  = Path("test_data/ir")
IMGSZ    = 640
CONF     = 0.25
IOU      = 0.45
DEVICE   = "cuda:0" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = {0: "car", 1: "truck", 2: "bus", 3: "van", 4: "freight car"}
COLORS = [
    (255,  56,  56), (255, 157,  51), ( 51, 255, 255),
    ( 56, 255, 132), (255,  51, 255), ( 51,  51, 255),
    (255, 200,  51), ( 51, 255,  56), (200,  51, 255),
    (255, 100, 100), (100, 255, 100), (100, 100, 255),
]
CELL        = 240   # cell size for input grids (smaller, two stacked)
CELL_RESULT = 420   # cell size for result grid (larger)
GAP         = 4     # gap between cells
GT_DIR  = Path("D:/workspace/cv/RGB-T-DroneVehicle/DroneVehicle_mini/labels/test/label")
# -----------------------------------------------------------------------------


def letterbox(img, new_shape=640, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_h, pad_w = new_shape - nh, new_shape - nw
    top, bottom = pad_h // 2, pad_h - pad_h // 2
    left, right = pad_w // 2, pad_w - pad_w // 2
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def preprocess(rgb_path, ir_path):
    rgb = cv2.imread(str(rgb_path))
    ir  = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
    rgb_lb, r, pad = letterbox(rgb, IMGSZ)
    ir_lb,  _, _   = letterbox(ir,  IMGSZ, color=(114,))
    rgb_lb_rgb = cv2.cvtColor(rgb_lb, cv2.COLOR_BGR2RGB)
    rgb_t = torch.from_numpy(rgb_lb_rgb).permute(2, 0, 1).float() / 255.0
    ir_t  = torch.from_numpy(ir_lb).unsqueeze(0).float() / 255.0
    tensor = torch.cat([rgb_t, ir_t], dim=0).unsqueeze(0)
    ir_bgr = cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)
    return tensor, r, pad, rgb, ir_bgr


def scale_boxes_fn(boxes, r, pad, orig_shape):
    boxes = boxes.clone().float()
    boxes[:, [0, 2]] -= pad[0]
    boxes[:, [1, 3]] -= pad[1]
    boxes /= r
    h, w = orig_shape[:2]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, h)
    return boxes


def draw_detections(img_bgr, boxes, scores, cls_ids):
    vis = img_bgr.copy()
    for box, score, cid in zip(boxes, scores, cls_ids):
        x1, y1, x2, y2 = map(int, box)
        cid = int(cid)
        color = COLORS[cid % len(COLORS)]
        label = f"{CLASS_NAMES.get(cid, str(cid))} {score:.2f}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis, (x1, y1 - th - 4), (x1 + tw, y1), color, -1)
        cv2.putText(vis, label, (x1, y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return vis


def get_model_stats(nn_model):
    params_m = sum(p.numel() for p in nn_model.parameters()) / 1e6
    gflops = None
    try:
        from thop import profile as thop_profile
        dummy = torch.zeros(1, 4, IMGSZ, IMGSZ).to(next(nn_model.parameters()).device)
        with torch.no_grad():
            macs, _ = thop_profile(nn_model, inputs=(dummy,), verbose=False)
        gflops = macs * 2 / 1e9
    except Exception:
        pass
    return params_m, gflops


def load_gt(stem, img_shape):
    """Load YOLO-format GT labels; returns (boxes_xyxy, cls_ids) in pixel coords."""
    label_file = GT_DIR / f"{stem}.txt"
    if not label_file.exists():
        return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.int32)
    h, w = img_shape[:2]
    boxes, cls_ids = [], []
    for line in label_file.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c, cx, cy, bw, bh = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w
        y2 = (cy + bh / 2) * h
        boxes.append([x1, y1, x2, y2])
        cls_ids.append(c)
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.int32)
    return np.array(boxes, dtype=np.float32), np.array(cls_ids, dtype=np.int32)


def iou_matrix(boxes_a, boxes_b):
    """Compute IoU between every pair of boxes. boxes: [N,4] xyxy."""
    ax1, ay1, ax2, ay2 = boxes_a[:, 0], boxes_a[:, 1], boxes_a[:, 2], boxes_a[:, 3]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
    inter_x1 = np.maximum(ax1[:, None], bx1[None, :])
    inter_y1 = np.maximum(ay1[:, None], by1[None, :])
    inter_x2 = np.minimum(ax2[:, None], bx2[None, :])
    inter_y2 = np.minimum(ay2[:, None], by2[None, :])
    inter = np.maximum(inter_x2 - inter_x1, 0) * np.maximum(inter_y2 - inter_y1, 0)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def compute_ap50_per_class(pred_boxes, pred_scores, pred_cls,
                           gt_boxes, gt_cls, nc=5, iou_thr=0.5):
    """
    Compute per-class AP@50 for a single image.
    Returns dict {class_id: ap_value} and overall mAP50.
    """
    ap_per_cls = {}
    for c in range(nc):
        pd_mask = pred_cls == c
        gt_mask = gt_cls == c
        pd_b = pred_boxes[pd_mask]
        pd_s = pred_scores[pd_mask]
        gt_b = gt_boxes[gt_mask]
        n_gt = len(gt_b)

        if n_gt == 0 and len(pd_b) == 0:
            continue
        if n_gt == 0:
            ap_per_cls[c] = 0.0
            continue
        if len(pd_b) == 0:
            ap_per_cls[c] = 0.0
            continue

        # sort by descending score
        order = np.argsort(-pd_s)
        pd_b, pd_s = pd_b[order], pd_s[order]

        iou = iou_matrix(pd_b, gt_b)   # [Npd, Ngt]
        matched_gt = np.zeros(n_gt, dtype=bool)
        tp = np.zeros(len(pd_b))
        fp = np.zeros(len(pd_b))

        for i in range(len(pd_b)):
            best_iou = iou_thr - 1e-9
            best_j = -1
            for j in range(n_gt):
                if not matched_gt[j] and iou[i, j] > best_iou:
                    best_iou = iou[i, j]
                    best_j = j
            if best_j >= 0:
                tp[i] = 1
                matched_gt[best_j] = True
            else:
                fp[i] = 1

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recall    = tp_cum / n_gt
        precision = tp_cum / (tp_cum + fp_cum + 1e-9)

        # AP via 101-point interpolation
        ap = 0.0
        for thr in np.linspace(0, 1, 101):
            p = precision[recall >= thr].max() if np.any(recall >= thr) else 0.0
            ap += p / 101
        ap_per_cls[c] = ap

    if not ap_per_cls:
        return ap_per_cls, 0.0
    return ap_per_cls, float(np.mean(list(ap_per_cls.values())))


def decode_preds(raw, conf_thr, iou_thr):
    """
    Decode raw YOLO output. raw may be list/tuple (multi-scale) or a single tensor.
    YOLOv8 detect head format: [B, 4+nc, num_anchors], first 4 dims are cx cy w h.
    """
    # take first element (detect head), ignore aux outputs
    if isinstance(raw, (list, tuple)):
        pred = raw[0]
    else:
        pred = raw

    # pred shape: [B, 4+nc, A] or [B, A, 4+nc]
    if pred.ndim == 3:
        if pred.shape[1] < pred.shape[2]:
            # [B, 4+nc, A] -> [B, A, 4+nc]
            pred = pred.permute(0, 2, 1)
    # take batch index 0
    pred = pred[0]  # [A, 4+nc]

    nc = pred.shape[1] - 4
    box_raw = pred[:, :4]
    cls_raw = pred[:, 4:]

    # cx cy w h -> x1 y1 x2 y2
    cx, cy, w, h = box_raw[:, 0], box_raw[:, 1], box_raw[:, 2], box_raw[:, 3]
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    boxes = torch.stack([x1, y1, x2, y2], dim=1)

    scores, cls_ids = cls_raw.max(dim=1)

    # confidence threshold filter
    mask = scores >= conf_thr
    boxes, scores, cls_ids = boxes[mask], scores[mask], cls_ids[mask]

    if len(boxes) == 0:
        return boxes, scores, cls_ids

    # torchvision NMS
    try:
        import torchvision
        keep = torchvision.ops.nms(boxes.float(), scores.float(), iou_thr)
        return boxes[keep], scores[keep], cls_ids[keep]
    except Exception:
        return boxes, scores, cls_ids


def make_grid(imgs_bgr, fps_list, title, metrics_list=None, cell=CELL, gap=GAP):
    """
    Tile 9 BGR images into a 3x3 grid.
    fps_list=None skips the FPS overlay.
    metrics_list: list of str lines per image, drawn at bottom of each cell.
    Returns an RGB PIL Image.
    """
    n = len(imgs_bgr)
    grid_size = 3 * cell + 4 * gap
    canvas = np.full((grid_size, grid_size, 3), 40, dtype=np.uint8)

    for idx in range(n):
        row, col = divmod(idx, 3)
        y0 = gap + row * (cell + gap)
        x0 = gap + col * (cell + gap)

        img = cv2.resize(imgs_bgr[idx], (cell, cell))
        canvas[y0:y0+cell, x0:x0+cell] = img

        # FPS overlay (red, top-left)
        if fps_list is not None and idx < len(fps_list):
            fps_str = f"{fps_list[idx]:.1f} FPS"
            cv2.putText(canvas, fps_str, (x0 + 4, y0 + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 255), 2, cv2.LINE_AA)

        # per-image metrics (white, bottom area)
        if metrics_list is not None and idx < len(metrics_list):
            lines = metrics_list[idx]
            font_scale = 0.52
            line_h = 18
            total_h = len(lines) * line_h + 6
            # semi-transparent dark background
            y_bg = y0 + cell - total_h
            overlay = canvas.copy()
            cv2.rectangle(overlay, (x0, y_bg), (x0 + cell, y0 + cell), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0, canvas)
            for li, line in enumerate(lines):
                ty = y0 + cell - total_h + 6 + li * line_h + line_h - 2
                cv2.putText(canvas, line, (x0 + 4, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (220, 220, 220), 1, cv2.LINE_AA)

        name_str = f"#{idx+1}"
        cv2.putText(canvas, name_str, (x0 + cell - 30, y0 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)

    # title bar (ASCII only to avoid cv2.putText encoding issues)
    title_bar = np.full((30, grid_size, 3), 20, dtype=np.uint8)
    cv2.putText(title_bar, title, (gap, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    canvas = np.vstack([title_bar, canvas])

    return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))


def show_window(rgb_pil, ir_pil, result_pil, params_m, gflops):
    """
    Layout:
      Left column  (weight=1): RGB grid (top) + IR grid (bottom), stacked vertically
      Right column (weight=2): Detection results grid, full height
    """
    root = tk.Tk()
    root.title("MROD-YOLO  exp002  Inference Results")
    root.configure(bg="#1a1a1a")
    root.resizable(True, True)

    # top info bar
    if gflops is not None:
        info = (f"Params: {params_m:.2f}M    GFLOPs: {gflops:.2f}G"
                f"    Weights: exp002/best.pt    Device: {DEVICE}")
    else:
        info = (f"Params: {params_m:.2f}M    GFLOPs: N/A (pip install thop)"
                f"    Weights: exp002/best.pt    Device: {DEVICE}")

    lbl_info = tk.Label(root, text=info, bg="#1a1a1a", fg="#00ff88",
                        font=("Consolas", 11), pady=6)
    lbl_info.pack(side=tk.TOP, fill=tk.X)

    hint = tk.Label(root, text="Press Q or close to exit",
                    bg="#1a1a1a", fg="#888888", font=("Consolas", 9), pady=2)
    hint.pack(side=tk.BOTTOM)

    platform_lbl = tk.Label(
        root,
        text="Platform: NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM)",
        bg="#1a1a1a", fg="#4da6ff",
        font=("Consolas", 11, "bold"), pady=4,
    )
    platform_lbl.pack(side=tk.BOTTOM)

    # main frame: 2 columns
    frame = tk.Frame(root, bg="#1a1a1a")
    frame.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
    frame.columnconfigure(0, weight=1)   # left: input grids
    frame.columnconfigure(1, weight=2)   # right: result grid (wider)
    frame.rowconfigure(0, weight=1)

    # left sub-frame: RGB on top, IR on bottom
    left_frame = tk.Frame(frame, bg="#1a1a1a")
    left_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
    left_frame.rowconfigure(0, weight=1)
    left_frame.rowconfigure(1, weight=1)
    left_frame.columnconfigure(0, weight=1)

    canvas_rgb = tk.Canvas(left_frame, bg="#1a1a1a", bd=0, highlightthickness=0)
    canvas_ir  = tk.Canvas(left_frame, bg="#1a1a1a", bd=0, highlightthickness=0)
    canvas_rgb.grid(row=0, column=0, sticky="nsew", pady=(0, 3))
    canvas_ir.grid( row=1, column=0, sticky="nsew", pady=(3, 0))

    # right canvas: result grid
    canvas_res = tk.Canvas(frame, bg="#1a1a1a", bd=0, highlightthickness=0)
    canvas_res.grid(row=0, column=1, sticky="nsew", padx=(4, 0))

    orig_input_w, orig_input_h = rgb_pil.size    # RGB and IR grids are same size
    orig_res_w,   orig_res_h   = result_pil.size

    _refs = {}

    def _redraw(event=None):
        # left top: RGB
        for canvas, pil_img, ow, oh, key in [
            (canvas_rgb, rgb_pil,    orig_input_w, orig_input_h, "rgb"),
            (canvas_ir,  ir_pil,     orig_input_w, orig_input_h, "ir"),
            (canvas_res, result_pil, orig_res_w,   orig_res_h,   "res"),
        ]:
            cw = canvas.winfo_width()
            ch = canvas.winfo_height()
            if cw < 2 or ch < 2:
                continue
            scale = min(cw / ow, ch / oh)
            nw = max(1, int(ow * scale))
            nh = max(1, int(oh * scale))
            resized = pil_img.resize((nw, nh), Image.LANCZOS)
            tk_img = ImageTk.PhotoImage(resized)
            _refs[key] = tk_img
            canvas.delete("all")
            canvas.create_image(cw // 2, ch // 2, anchor="center", image=tk_img)

    root.bind("<Configure>", _redraw)
    root.bind("<q>", lambda e: root.destroy())
    root.bind("<Q>", lambda e: root.destroy())

    root.state("zoomed")
    root.after(50, _redraw)
    root.mainloop()


def main():
    device = torch.device(DEVICE)
    print(f"[INFO] Loading weights: {BEST_PT}")
    yolo = YOLO(BEST_PT)
    nn_model = yolo.model.to(device).eval()

    print("[INFO] Computing params and GFLOPs ...")
    params_m, gflops = get_model_stats(nn_model)
    if gflops is not None:
        print(f"[INFO] Params: {params_m:.2f}M   GFLOPs: {gflops:.2f}G")
    else:
        print(f"[INFO] Params: {params_m:.2f}M   GFLOPs: N/A (pip install thop)")

    stems = sorted(p.stem for p in TEST_RGB.glob("*.jpg"))
    print(f"[INFO] Found {len(stems)} image pairs: {stems}")

    input_imgs  = []   # original BGR
    ir_imgs     = []   # IR as BGR
    result_imgs = []   # BGR with detection boxes
    times_ms    = []

    with torch.no_grad():
        for stem in stems:
            rgb_path = TEST_RGB / f"{stem}.jpg"
            ir_path  = TEST_IR  / f"{stem}.jpg"

            tensor, r, pad, orig_rgb, orig_ir = preprocess(rgb_path, ir_path)
            tensor = tensor.to(device)

            t0 = time.perf_counter()
            raw = nn_model(tensor)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            elapsed_ms = (t1 - t0) * 1000
            times_ms.append(elapsed_ms)

            boxes, scores, cls_ids = decode_preds(raw, CONF, IOU)

            # rescale boxes back to original image coords
            if len(boxes) > 0:
                boxes = scale_boxes_fn(boxes, r, pad, orig_rgb.shape)
                boxes_np  = boxes.cpu().numpy()
                scores_np = scores.cpu().numpy()
                cls_np    = cls_ids.cpu().numpy()
            else:
                boxes_np = scores_np = cls_np = np.zeros((0,), dtype=np.float32)

            vis = draw_detections(orig_rgb, boxes_np, scores_np, cls_np)
            input_imgs.append(orig_rgb)
            ir_imgs.append(orig_ir)
            result_imgs.append(vis)

            fps = 1000.0 / elapsed_ms
            print(f"  {stem}: {fps:.1f} FPS  det={len(boxes_np)}")

    fps_list = [1000.0 / t for t in times_ms]

    # build grids
    rgb_grid    = make_grid(input_imgs,  None,     "Input Images (RGB)")
    ir_grid     = make_grid(ir_imgs,     None,     "Input Images (IR)")
    result_grid = make_grid(result_imgs, fps_list, "Detection Results",
                            cell=CELL_RESULT)

    print("[INFO] Opening visualization window ...")
    show_window(rgb_grid, ir_grid, result_grid, params_m, gflops)


if __name__ == "__main__":
    main()

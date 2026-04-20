"""
Compute final mIoU and Dice on test/validation sets.
Run after export_masks.py. Prints a clean metrics table.
"""
import torch, cv2, numpy as np
from pathlib import Path
from torchmetrics import JaccardIndex
from torchmetrics.classification import BinaryF1Score

PRED_DIR = Path("predictions_yoloe")
TEST_SETS = [
    {
        "name": "Drywall Joint (valid set)",
        "img_dir": Path("datasets/join-detect/valid/images"),
        "lbl_dir": Path("datasets/join-detect/valid/labels"),
        "prompt":  "segment_taping_area",
        "cls_idx": 0,
    },
    {
        "name": "Crack (test set)",
        "img_dir": Path("datasets/crack-split/test/images"),
        "lbl_dir": Path("datasets/crack-split/test/labels"),
        "prompt":  "segment_crack",
        "cls_idx": 1,
    },
]

def load_gt(lbl_path, cls_idx, h, w):
    mask = np.zeros((h, w), dtype=np.uint8)
    if not Path(lbl_path).exists():
        return mask
    for line in Path(lbl_path).read_text().strip().splitlines():
        parts = line.split()
        if not parts or int(parts[0]) != cls_idx:
            continue
        coords = list(map(float, parts[1:]))
        if len(coords) == 4:
            # YOLO detection format: cx, cy, bw, bh (normalized)
            cx, cy, bw, bh = coords
            x1 = int((cx - bw/2) * w)
            y1 = int((cy - bh/2) * h)
            x2 = int((cx + bw/2) * w)
            y2 = int((cy + bh/2) * h)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        else:
            # YOLO segmentation format: polygon points
            pts = np.array(coords).reshape(-1, 2)
            pts[:, 0] *= w
            pts[:, 1] *= h
            cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    return mask

print(f"\n{'='*60}")
print(f"{'Prompt':<35} {'mIoU':>8} {'Dice':>8} {'N':>6}")
print(f"{'='*60}")

all_mious, all_dices = [], []

for ds in TEST_SETS:
    miou_m = JaccardIndex(task="binary")
    dice_m = BinaryF1Score()
    n = 0
    for img_path in sorted(ds["img_dir"].glob("*")):
        if img_path.suffix.lower() not in [".jpg",".jpeg",".png"]:
            continue
        pred_path = PRED_DIR / f"{img_path.stem}__{ds['prompt']}.png"
        if not pred_path.exists():
            continue
        pred = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)
        h, w = pred.shape
        gt   = load_gt(ds["lbl_dir"] / (img_path.stem+".txt"), ds["cls_idx"], h, w)
        pred_t = torch.tensor((pred > 127).astype(np.int32))
        gt_t   = torch.tensor((gt > 127).astype(np.int32))
        miou_m.update(pred_t, gt_t)
        dice_m.update(pred_t, gt_t)
        n += 1
    miou = miou_m.compute().item()
    dice = dice_m.compute().item()
    all_mious.append(miou); all_dices.append(dice)
    print(f"{ds['name']:<35} {miou:>8.4f} {dice:>8.4f} {n:>6}")

print(f"{'-'*60}")
print(f"{'Mean':<35} {np.mean(all_mious):>8.4f} {np.mean(all_dices):>8.4f}")
print(f"{'='*60}\n")

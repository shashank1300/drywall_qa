"""
Generate orig | GT | pred visual comparison grids for the report.
Run after export_masks.py has populated the predictions/ folder.
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import random

random.seed(9)

PRED_DIR  = Path("predictions")
VAL_IMGS  = [
    Path("datasets/join-detect/valid/images"),
    Path("datasets/crack-split/valid/images"),
]
VAL_LBLS  = [
    Path("datasets/join-detect/valid/labels"),
    Path("datasets/crack-split/valid/labels"),
]
OUT_DIR   = Path("visuals")
OUT_DIR.mkdir(exist_ok=True)

PROMPT_MAP = {
    "drywall-join": ("segment_taping_area", 0),
    "crack":        ("segment_crack", 1),
}

def load_gt_mask(lbl_path, cls_idx, h, w):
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

def make_grid(img_path, lbl_path, pred_path, cls_idx, title):
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    gt   = load_gt_mask(lbl_path, cls_idx, h, w)
    pred = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE) if pred_path.exists() \
           else np.zeros((h, w), dtype=np.uint8)
    pred = cv2.resize(pred, (w, h))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle(title, fontsize=13, fontweight='bold')
    for ax, data, label, cmap in zip(
        axes,
        [img, gt, pred],
        ["Original", "Ground Truth", "Prediction"],
        [None, "gray", "gray"]
    ):
        ax.imshow(data, cmap=cmap)
        ax.set_title(label, fontsize=11)
        ax.axis("off")
    plt.tight_layout()
    return fig

# Collect samples: 2 drywall + 2 crack
samples = []
for img_dir, lbl_dir in zip(VAL_IMGS, VAL_LBLS):
    all_imgs = sorted(img_dir.glob("*"))
    random.shuffle(all_imgs)
    for img_path in all_imgs[:2]:
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        # determine class from directory name
        if "join" in str(img_dir):
            label_key, prompt_key, cls_idx = "drywall-join", "segment_taping_area", 0
        else:
            label_key, prompt_key, cls_idx = "crack", "segment_crack", 1
        pred_path = PRED_DIR / f"{img_path.stem}__{prompt_key}.png"
        samples.append((img_path, lbl_path, pred_path, cls_idx, label_key))

for i, (img_path, lbl_path, pred_path, cls_idx, label) in enumerate(samples):
    category = "Correct" if i < 2 else "Analysis"
    title = f"Example {i+1} — {label.replace('-', ' ').title()} ({category})"
    fig = make_grid(img_path, lbl_path, pred_path, cls_idx, title)
    out = OUT_DIR / f"ex{i+1}_{label.replace('-','_')}.png"
    fig.savefig(str(out), dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")

print(f"\nAll visuals saved to {OUT_DIR}/")

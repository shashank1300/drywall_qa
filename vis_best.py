# visualize_best.py
import os, glob, cv2, torch
import numpy as np
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation

DEVICE     = "cuda"
MODEL_PATH = "checkpoints/clipseg_v3"
IMG_DIR    = Path("datasets/join-detect/valid/images")
LBL_DIR    = Path("datasets/join-detect/valid/labels")
CLS_IDX    = 0
THRESHOLD  = 0.67
PROMPT     = "drywall joint seam tape construction wall"
TOP_N      = 6   # how many best examples to show

processor = CLIPSegProcessor.from_pretrained(MODEL_PATH)
model     = CLIPSegForImageSegmentation.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval()

def load_gt(lbl_path, h, w):
    mask = np.zeros((h, w), dtype=np.uint8)
    if not Path(lbl_path).exists():
        return mask
    with open(lbl_path) as f:
        for line in f:
            parts = line.strip().split()
            if not parts or int(parts[0]) != CLS_IDX:
                continue
            coords = list(map(float, parts[1:]))
            if len(coords) == 4:
                cx, cy, bw, bh = coords
                x1,y1 = int((cx-bw/2)*w), int((cy-bh/2)*h)
                x2,y2 = int((cx+bw/2)*w), int((cy+bh/2)*h)
                cv2.rectangle(mask, (x1,y1),(x2,y2), 255,-1)
            elif len(coords) >= 6:
                pts = np.array(coords).reshape(-1,2)
                pts[:,0] *= w; pts[:,1] *= h
                cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    return mask

def compute_iou(pred, gt):
    p, g = pred.astype(bool), gt.astype(bool)
    inter = (p & g).sum()
    union = (p | g).sum()
    return float(inter/union) if union > 0 else 1.0

# ── collect IoU for every image ─────────────────────────────────────────────
records = []
img_paths = sorted(IMG_DIR.glob("*.jpg"))

for img_path in img_paths:
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    gt = load_gt(LBL_DIR / (img_path.stem + ".txt"), h, w)
    if gt.max() == 0:
        continue

    enc = processor(text=PROMPT, images=img, return_tensors="pt",
                    padding="max_length", max_length=77, truncation=True)
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits

    prob = torch.sigmoid(logits.squeeze()).cpu().numpy()
    prob = np.array(Image.fromarray(prob).resize((w, h), Image.BILINEAR))
    pred = prob > THRESHOLD

    iou = compute_iou(pred, gt)
    records.append((iou, img_path, gt, pred))

# ── sort and plot top N ──────────────────────────────────────────────────────
records.sort(key=lambda x: x[0], reverse=True)

print(f"\nTop {TOP_N} taping area IoUs:")
for iou, p, _, _ in records[:TOP_N]:
    print(f"  {iou:.4f}  {p.name}")

print(f"\nBottom {TOP_N} taping area IoUs:")
for iou, p, _, _ in records[-TOP_N:]:
    print(f"  {iou:.4f}  {p.name}")

fig, axes = plt.subplots(TOP_N, 3, figsize=(10, TOP_N * 3))
fig.suptitle("Best Taping Area Predictions (V3)", fontsize=14, fontweight="bold")

for row, (iou, img_path, gt, pred) in enumerate(records[:TOP_N]):
    img = np.array(Image.open(img_path).convert("RGB"))
    axes[row, 0].imshow(img);             axes[row, 0].set_title("Original")
    axes[row, 1].imshow(gt, cmap="gray"); axes[row, 1].set_title("Ground Truth")
    axes[row, 2].imshow(pred, cmap="gray"); axes[row, 2].set_title(f"Pred  IoU={iou:.3f}")
    for ax in axes[row]: ax.axis("off")

plt.tight_layout()
plt.savefig("best_taping_area_predictions.png", dpi=120, bbox_inches="tight")
print("\nSaved: best_taping_area_predictions.png")

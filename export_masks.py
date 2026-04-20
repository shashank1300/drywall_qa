import torch, cv2, numpy as np, time
from pathlib import Path
from PIL import Image
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "checkpoints/clipseg_v3"
OUT_DIR = Path("predictions")
OUT_DIR.mkdir(exist_ok=True)

TEST_SETS = [
    {
        "img_dir": Path("datasets/join-detect/valid/images"),
        "prompt_label": "segment_taping_area",
        "prompt_text":  "drywall joint seam tape construction wall",
        "cls_idx": 0,
    },
    {
        "img_dir": Path("datasets/crack-split/test/images"),
        "prompt_label": "segment_crack",
        "prompt_text":  "crack fracture damage concrete surface",
        "cls_idx": 1,
    },
]

processor = CLIPSegProcessor.from_pretrained(MODEL_PATH)
model = CLIPSegForImageSegmentation.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval()

times = []
total = 0

def find_best_threshold(model, processor, img_dir, lbl_dir, prompt_text,
                        prompt_label, cls_idx, device, steps=18):
    """Sweep thresholds on val set, return the one maximising mIoU."""
    import torchmetrics
    imgs = sorted([p for p in Path(img_dir).glob("*")
                   if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])[:50]  # 50 samples enough

    best_t, best_miou = 0.5, 0.0
    for t in [i/steps for i in range(1, steps)]:
        miou_m = torchmetrics.JaccardIndex(task="binary")
        for img_path in imgs:
            image = Image.open(img_path).convert("RGB")
            w, h = image.size
            enc = processor(text=prompt_text, images=image,
                            return_tensors="pt", padding="max_length",
                            max_length=77, truncation=True)
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad():
                logits = model(**enc).logits
            mask = torch.sigmoid(logits.squeeze())
            mask_r = torch.nn.functional.interpolate(
                mask.unsqueeze(0).unsqueeze(0).float(),
                size=(h, w), mode="bilinear", align_corners=False
            ).squeeze().cpu()
            # load GT
            lbl_path = Path(lbl_dir) / (img_path.stem + ".txt")
            gt = load_gt_for_thresh(lbl_path, cls_idx, h, w)
            pred_t = (mask_r > t).int()
            gt_t   = torch.tensor((gt > 127).astype(np.int32))
            miou_m.update(pred_t, gt_t)
        miou = miou_m.compute().item()
        if miou > best_miou:
            best_miou, best_t = miou, t
        print(f"  t={t:.2f} → mIoU={miou:.4f}")
    print(f"  ✅ Best threshold: {best_t:.2f} (mIoU={best_miou:.4f})")
    return best_t

def load_gt_for_thresh(lbl_path, cls_idx, h, w):
    mask = np.zeros((h, w), dtype=np.uint8)
    if not Path(lbl_path).exists():
        return mask
    for line in Path(lbl_path).read_text().strip().splitlines():
        parts = line.split()
        if not parts or int(parts[0]) != cls_idx:
            continue
        coords = list(map(float, parts[1:]))
        if len(coords) == 4:
            cx, cy, bw, bh = coords
            x1 = int((cx - bw/2) * w); y1 = int((cy - bh/2) * h)
            x2 = int((cx + bw/2) * w); y2 = int((cy + bh/2) * h)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        else:
            pts = np.array(coords).reshape(-1, 2)
            pts[:, 0] *= w; pts[:, 1] *= h
            cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    return mask

CALIB_SETS = [
    {
        "img_dir":      Path("datasets/join-detect/valid/images"),
        "lbl_dir":      Path("datasets/join-detect/valid/labels"),
        "prompt_text":  "drywall joint seam tape construction wall",
        "prompt_label": "segment_taping_area",
        "cls_idx":      0,
    },
    {
        "img_dir":      Path("datasets/crack-split/valid/images"),  # valid not test
        "lbl_dir":      Path("datasets/crack-split/valid/labels"),
        "prompt_text":  "crack fracture damage concrete surface",
        "prompt_label": "segment_crack",
        "cls_idx":      1,
    },
]

print("\n🔍 Calibrating thresholds on validation sets...")
THRESHOLDS = {}
for c in CALIB_SETS:
    print(f"\nCalibrating: {c['prompt_label']}")
    t = find_best_threshold(
        model, processor,
        c["img_dir"], c["lbl_dir"],
        c["prompt_text"], c["prompt_label"], c["cls_idx"],
        DEVICE
    )
    THRESHOLDS[c["prompt_label"]] = t

print(f"\nFinal thresholds: {THRESHOLDS}")

for ds in TEST_SETS:
    img_dir = ds["img_dir"]
    prompt_label = ds["prompt_label"]
    prompt_text  = ds["prompt_text"]

    imgs = sorted([p for p in img_dir.glob("*")
                   if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])

    for img_path in imgs:
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        enc = processor(
            text=prompt_text,
            images=image,
            return_tensors="pt",
            padding="max_length",
            max_length=77,
            truncation=True
        )
        enc = {k: v.to(DEVICE) for k, v in enc.items()}

        t0 = time.time()
        with torch.no_grad():
            logits = model(**enc).logits
        times.append(time.time() - t0)

        # Resize logits to original image size
        mask = torch.sigmoid(logits.squeeze())
        mask_resized = torch.nn.functional.interpolate(
            mask.unsqueeze(0).unsqueeze(0).float(),
            size=(h, w),
            mode="bilinear",
            align_corners=False
        ).squeeze().cpu().numpy()

        # Threshold → {0, 255} single-channel PNG
        threshold = THRESHOLDS[prompt_label]
        if "crack" in prompt_label:
            binary = ((mask_resized > THRESHOLDS[prompt_label]) * 255).astype(np.uint8)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        else:
            binary = ((mask_resized > THRESHOLDS[prompt_label]) * 255).astype(np.uint8)
        out_path = OUT_DIR / f"{img_path.stem}__{prompt_label}.png"
        cv2.imwrite(str(out_path), binary)
        total += 1

print(f"\n✅ Done. {total} masks saved to {OUT_DIR}/")
print(f"   Avg inference time: {np.mean(times)*1000:.1f} ms/image")
print(f"   Model size: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params")
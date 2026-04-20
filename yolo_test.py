import torch, cv2, numpy as np, time
from pathlib import Path
from ultralytics import YOLOE

DEVICE = 0 if torch.cuda.is_available() else "cpu"
OUT_DIR = Path("predictions_yoloe")
OUT_DIR.mkdir(exist_ok=True)

PROMPTS = ["segment wall joint tape", "segment crack"]  # shorter = better CLIP recall

TEST_SETS = [
    {
        "img_dir":      Path("datasets/join-detect/valid/images"),
        "prompt_text":  PROMPTS[0],
        "prompt_label": "segment_taping_area",
    },
    {
        "img_dir":      Path("datasets/crack-split/test/images"),
        "prompt_text":  PROMPTS[1],
        "prompt_label": "segment_crack",
    },
]

model = YOLOE("yoloe-26s-seg.pt")
model.set_classes(PROMPTS, model.get_text_pe(PROMPTS))

times = []
total = 0

for ds in TEST_SETS:
    imgs = sorted([p for p in ds["img_dir"].glob("*")
                   if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])
    print(f"\nProcessing {len(imgs)} images → '{ds['prompt_text']}'")

    # which class index matches this prompt
    cls_idx = PROMPTS.index(ds["prompt_text"])

    for img_path in imgs:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        t0 = time.time()
        results = model.predict(img, verbose=False, device=DEVICE)
        times.append(time.time() - t0)

        binary = np.zeros((h, w), dtype=np.uint8)
        r = results[0]
        if r.masks is not None:
            for mask_tensor, box_cls in zip(r.masks.data, r.boxes.cls.int()):
                if box_cls.item() == cls_idx:
                    m = cv2.resize(
                        mask_tensor.cpu().numpy(), (w, h),
                        interpolation=cv2.INTER_NEAREST
                    )
                    binary = np.maximum(binary, (m > 0.5).astype(np.uint8) * 255)

        cv2.imwrite(str(OUT_DIR / f"{img_path.stem}__{ds['prompt_label']}.png"), binary)
        total += 1

print(f"\n✅ Done. {total} masks saved to {OUT_DIR}/")
print(f"   Avg inference: {np.mean(times)*1000:.1f} ms/image")

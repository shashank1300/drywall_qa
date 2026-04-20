import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
from torchmetrics import JaccardIndex
from torchmetrics.classification import BinaryF1Score
from clipseg_dataset import DrywallSegDataset
from pathlib import Path
import json

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE = "/home/shash/projects/seg/datasets"
EPOCHS = 40
BATCH = 32
LR = 5e-5
IMG_SIZE = 512  # CLIPSeg native resolution

PROMPTS = {
    0: "drywall joint seam tape construction wall",
    1: "crack fracture damage concrete surface"
}

processor = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
model = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined")

# Freeze CLIP backbone — only train the decoder
for name, param in model.named_parameters():
    if "decoder" not in name:
        param.requires_grad = False

model.to(DEVICE)

for name, param in model.named_parameters():
    if any(f"clip.vision_model.encoder.layers.{i}" in name for i in [10, 11]):
        param.requires_grad = True

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable params: {trainable/1e6:.1f}M")

train_ds = DrywallSegDataset(
    img_dirs=[f"{BASE}/join-detect/train/images", f"{BASE}/crack-split/train/images"],
    lbl_dirs=[f"{BASE}/join-detect/train/labels", f"{BASE}/crack-split/train/labels"],
    prompts_map=PROMPTS, processor=processor,
    training=True, use_clahe=True 
)
val_ds = DrywallSegDataset(
    img_dirs=[f"{BASE}/join-detect/valid/images", f"{BASE}/crack-split/valid/images"],
    lbl_dirs=[f"{BASE}/join-detect/valid/labels", f"{BASE}/crack-split/valid/labels"],
    prompts_map=PROMPTS, processor=processor,
    training=False, use_clahe=True
)

train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=4)
val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=4)

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()), lr=LR
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

def dice_loss(logits, targets, smooth=1.0):
    probs = torch.sigmoid(logits)
    # Flatten spatial dims
    probs_f = probs.view(probs.size(0), -1)
    targets_f = targets.view(targets.size(0), -1)
    intersection = (probs_f * targets_f).sum(dim=1)
    dice = (2 * intersection + smooth) / (probs_f.sum(dim=1) + targets_f.sum(dim=1) + smooth)
    return 1 - dice.mean()

def focal_loss(logits, targets, gamma=2.0, alpha=0.25):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction='none'
    )
    pt = torch.exp(-bce)
    return (alpha * (1 - pt) ** gamma * bce).mean()

def combined_loss(logits, targets, gamma=2.0, alpha=0.25, dice_weight=0.5):
    fl = focal_loss(logits, targets, gamma=gamma, alpha=alpha)
    dl = dice_loss(logits, targets)
    return (1 - dice_weight) * fl + dice_weight * dl

miou_metric = JaccardIndex(task="binary").to(DEVICE)
dice_metric = BinaryF1Score().to(DEVICE)

best_miou = 0
history = []

for epoch in range(EPOCHS):
    # --- Train ---
    model.train()
    train_loss = 0
    for batch in train_loader:
        pv  = batch["pixel_values"].to(DEVICE)
        ids = batch["input_ids"].to(DEVICE)
        attn = batch["attention_mask"].to(DEVICE)
        mask = batch["mask"].to(DEVICE)

        outputs = model(pixel_values=pv, input_ids=ids, attention_mask=attn)
        logits = outputs.logits  # (B, H, W)

        # Resize logits to mask size
        logits_r = torch.nn.functional.interpolate(
            logits.unsqueeze(1), size=mask.shape[-2:], mode="bilinear"
        ).squeeze(1)

        loss = combined_loss(logits_r, mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    scheduler.step()

    # --- Validate ---
    model.eval()
    miou_metric.reset(); dice_metric.reset()
    with torch.no_grad():
        for batch in val_loader:
            pv  = batch["pixel_values"].to(DEVICE)
            ids = batch["input_ids"].to(DEVICE)
            attn = batch["attention_mask"].to(DEVICE)
            mask = batch["mask"].to(DEVICE)
            outputs = model(pixel_values=pv, input_ids=ids, attention_mask=attn)
            logits = outputs.logits
            logits_r = torch.nn.functional.interpolate(
                logits.unsqueeze(1), size=mask.shape[-2:], mode="bilinear"
            ).squeeze(1)
            preds = (torch.sigmoid(logits_r) > 0.5).int()
            miou_metric.update(preds, mask.int())
            dice_metric.update(preds, mask.int())

    miou = miou_metric.compute().item()
    dice = dice_metric.compute().item()
    avg_loss = train_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | mIoU: {miou:.4f} | Dice: {dice:.4f}")
    history.append({"epoch": epoch+1, "loss": avg_loss, "miou": miou, "dice": dice})

    if miou > best_miou:
        best_miou = miou
        model.save_pretrained("checkpoints/clipseg_v4")
        processor.save_pretrained("checkpoints/clipseg_v4")
        print(f"  ✅ Saved best model (mIoU={best_miou:.4f})")

json.dump(history, open("checkpoints/clipseg_history.json", "w"), indent=2)
print(f"\nDone. Best mIoU: {best_miou:.4f}")

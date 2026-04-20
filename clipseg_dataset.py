import os
from pathlib import Path
from PIL import Image, ImageEnhance
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from transformers import CLIPSegProcessor
import random

def apply_clahe(pil_image):
    img = np.array(pil_image.convert("RGB"))
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))

def augment(image, mask_np, training=True):
    if not training:
        return image, mask_np
    if random.random() > 0.5:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
        mask_np = np.fliplr(mask_np)
    if random.random() > 0.5:
        k = random.choice([1, 2, 3])
        image = image.rotate(k * 90, expand=True)
        mask_np = np.rot90(mask_np, k)
    if random.random() > 0.5:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.75, 1.25))
    if random.random() > 0.5:
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.75, 1.25))
    return image, np.ascontiguousarray(mask_np)

class DrywallSegDataset(Dataset):
    def __init__(self, img_dirs, lbl_dirs, prompts_map, processor, img_size=512, training=True, use_clahe=True):
        self.training = training
        self.use_clahe = use_clahe
        self.processor = processor
        self.img_size = img_size
        self.prompts_map = prompts_map
        self.samples = []  # (img_path, lbl_path, prompt, class_idx)

        for img_dir, lbl_dir in zip(img_dirs, lbl_dirs):
            for img_path in sorted(Path(img_dir).glob("*")):
                if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                    continue
                lbl_path = Path(lbl_dir) / (img_path.stem + ".txt")
                if not lbl_path.exists():
                    continue
                # Read which classes are present
                lines = lbl_path.read_text().strip().splitlines()
                present = set(int(l.split()[0]) for l in lines if l.strip())
                for cls_idx, prompt in prompts_map.items():
                    self.samples.append((img_path, lbl_path, prompt, cls_idx))

    def __len__(self):
        return len(self.samples)

    def _make_mask(self, lbl_path, cls_idx, img_w, img_h):
        import cv2
        mask = np.zeros((img_h, img_w), dtype=np.float32)
        lines = Path(lbl_path).read_text().strip().splitlines()
        for line in lines:
            parts = line.split()
            if int(parts[0]) != cls_idx:
                continue
            
            coords = list(map(float, parts[1:]))

            if len(coords) == 4:
                cx, cy, bw, bh = coords
                x1 = int((cx - bw/2) * img_w)
                y1 = int((cy - bh/2) * img_h)
                x2 = int((cx + bw/2) * img_w)
                y2 = int((cy + bh/2) * img_h)
                cv2.rectangle(mask, (x1, y1), (x2, y2), 1.0, -1)
            else:
                pts = np.array(coords).reshape(-1, 2)
                pts[:, 0] *= img_w
                pts[:, 1] *= img_h
                cv2.fillPoly(mask, [pts.astype(np.int32)], 1.0)
        return mask


    def __getitem__(self, idx):
        img_path, lbl_path, prompt, cls_idx = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        w, h = image.size
        mask = self._make_mask(lbl_path, cls_idx, w, h)

        if self.use_clahe:
            image = apply_clahe(image)

        image, mask = augment(image, mask, self.training)

        mask_img = Image.fromarray(mask).resize(
            (self.img_size, self.img_size), Image.NEAREST
        )
        mask_tensor = torch.tensor(np.array(mask_img), dtype=torch.float32)

        encoding = self.processor(
            text=prompt,
            images=image,
            return_tensors="pt",
            padding="max_length",
            max_length=77,
            truncation=True
        )
        return {
            "pixel_values": encoding["pixel_values"].squeeze(0),
            "input_ids":    encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "mask": mask_tensor,
        }

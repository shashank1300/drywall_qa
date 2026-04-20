# Prompted Segmentation for Drywall QA

Text-conditioned binary segmentation of drywall joints and cracks using fine-tuned CLIPSeg.

## Environment

- Python 3.11
- PyTorch 2.11
- CUDA 13
- Hardware: RTX 4060 Mobile 8GB

```bash
python -m venv venv
source venv/bin/activate
pip install transformers accelerate torchmetrics torch torchvision \
            roboflow opencv-python matplotlib pillow
```

## Project Structure

```
seg/
├── datasets/
│   ├── join-detect/          # Dataset 1: Drywall-Join-Detect (Roboflow)
│   │   ├── train/images|labels
│   │   └── valid/images|labels
│   ├── crack-split/          # Dataset 2: Cracks (custom 80/10/10 split, seed=42)
│   │   ├── train/images|labels
│   │   ├── valid/images|labels
│   │   └── test/images|labels
│   └── data.yaml
├── clipseg_dataset.py        # Dataset class
├── train_clipseg.py          # Training script
├── export_masks.py           # Inference + mask export
├── visualize.py              # Generate orig|GT|pred grids
├── checkpoints/
│   ├── clipseg_best/         # Best checkpoint V1
│   ├── clipseg_v2/         # Best checkpoint V2
│   ├── clipseg_v3/         # Best checkpoint V3
├── predictions/              # Output masks: {id}__{prompt}.png
├── visuals/                  # Visual comparison grids for report
```

## Reproducing Training

```bash
# Run 1: No preprocessing
python train_clipseg.py

# Run 2: With CLAHE
python train_clipseg_clahe.py
```

Both scripts save best checkpoint by validation mIoU to `checkpoints/`.

## Generating Predictions

```bash
python export_masks.py
```

Output masks are saved to `predictions/` with filenames:
- `{image_id}__segment_taping_area.png`
- `{image_id}__segment_crack.png`

Format: single-channel PNG, values `{0, 255}`.

## Metrics

Evaluated on validation set (Dataset 1) and test set (Dataset 2) using:
- **mIoU** — `torchmetrics.JaccardIndex(task="binary")`
- **Dice** — `torchmetrics.classification.BinaryF1Score` (F1 = Dice for binary masks)

## Results
![Best Crack Predictions](visuals/best_crack_predictions.png)
![Best Join Predictions](visuals/best_taping_area_predictions.png)

"""
augment_dataset.py — Data Augmentation Pipeline for Sand Mining Detection
=========================================================================
Author: Olaniyan Peter Oluwashina
Paper:  Comparative Evaluation of Deep Learning Models for Sand Mining Detection
        in the Vietnamese Mekong Delta — Remote Sensing (MDPI), under review

Applies six geometric transformations to expand annotated dataset:
    1. Rotation 90°
    2. Rotation 180°
    3. Rotation 270°
    4. Horizontal flip
    5. Vertical flip
    6. Brightness adjustment

Usage:
    python scripts/augment_dataset.py \
        --input_dir annotated_dataset/ \
        --output_dir augmented_dataset/ \
        --factor 7
"""

import cv2
import os
import shutil
import numpy as np
import argparse
import random
from pathlib import Path
from tqdm import tqdm


def parse_yolo_label(label_path: str):
    """Parse YOLO TXT annotation file."""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split()
            if len(parts) == 5:
                cls = int(parts[0])
                x, y, w, h = map(float, parts[1:])
                boxes.append((cls, x, y, w, h))
    return boxes


def save_yolo_label(label_path: str, boxes):
    """Save YOLO TXT annotation file."""
    with open(label_path, 'w') as f:
        for cls, x, y, w, h in boxes:
            f.write(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


def rotate_90(image, boxes, k=1):
    """Rotate image 90*k degrees and transform bounding boxes."""
    h, w = image.shape[:2]
    image = np.rot90(image, k)
    new_boxes = []
    for cls, x, y, bw, bh in boxes:
        if k == 1:    # 90° CCW
            nx, ny, nw, nh = y, 1-x-bw, bh, bw
        elif k == 2:  # 180°
            nx, ny, nw, nh = 1-x-bw, 1-y-bh, bw, bh
        elif k == 3:  # 270° CCW
            nx, ny, nw, nh = 1-y-bh, x, bh, bw
        else:
            nx, ny, nw, nh = x, y, bw, bh
        new_boxes.append((cls, nx, ny, nw, nh))
    return image, new_boxes


def flip_horizontal(image, boxes):
    """Flip image horizontally and transform bounding boxes."""
    image = cv2.flip(image, 1)
    new_boxes = [(cls, 1-x-w, y, w, h) for cls, x, y, w, h in boxes]
    return image, new_boxes


def flip_vertical(image, boxes):
    """Flip image vertically and transform bounding boxes."""
    image = cv2.flip(image, 0)
    new_boxes = [(cls, x, 1-y-h, w, h) for cls, x, y, w, h in boxes]
    return image, new_boxes


def adjust_brightness(image, factor=0.5):
    """Adjust image brightness via HSV channel scaling."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float64)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def augment_dataset(input_dir: str,
                    output_dir: str,
                    augment_factor: int = 7,
                    train_split: float = 0.8,
                    seed: int = 42) -> dict:
    """
    Apply augmentation pipeline to annotated dataset and organise
    into YOLOv5-compatible directory structure.

    Args:
        input_dir:       Directory containing annotated images and YOLO TXT labels
        output_dir:      Output directory for augmented, organised dataset
        augment_factor:  Number of augmented copies per original image
        train_split:     Fraction of data for training (remainder = validation)
        seed:            Random seed for reproducibility

    Returns:
        Dictionary with dataset statistics
    """
    random.seed(seed)
    np.random.seed(seed)

    # Create output structure
    for split in ['train', 'val']:
        Path(f"{output_dir}/images/{split}").mkdir(parents=True, exist_ok=True)
        Path(f"{output_dir}/labels/{split}").mkdir(parents=True, exist_ok=True)

    # Collect annotated pairs
    input_path = Path(input_dir)
    pairs = []
    for img_path in input_path.glob("*.jpg"):
        lbl_path = img_path.with_suffix('.txt')
        if lbl_path.exists():
            pairs.append((img_path, lbl_path))

    if not pairs:
        print(f"No annotated image-label pairs found in {input_dir}")
        return {}

    print(f"Found {len(pairs)} annotated pairs")

    # Define augmentation transformations
    transforms = [
        ("rot90",   lambda img, boxes: rotate_90(img, boxes, k=1)),
        ("rot180",  lambda img, boxes: rotate_90(img, boxes, k=2)),
        ("rot270",  lambda img, boxes: rotate_90(img, boxes, k=3)),
        ("fliph",   flip_horizontal),
        ("flipv",   flip_vertical),
        ("bright",  lambda img, boxes: (adjust_brightness(img, 0.5), boxes)),
    ]

    # Apply augmentation
    augmented = []
    print("\nApplying augmentations...")

    for img_path, lbl_path in tqdm(pairs, desc="Augmenting"):
        image = cv2.imread(str(img_path))
        boxes = parse_yolo_label(str(lbl_path))

        if image is None or not boxes:
            continue

        # Copy original
        augmented.append((image.copy(), boxes.copy(), img_path.stem + "_orig"))

        # Apply each transform
        for name, transform in transforms[:augment_factor]:
            try:
                aug_img, aug_boxes = transform(image.copy(), boxes.copy())
                augmented.append((aug_img, aug_boxes, f"{img_path.stem}_{name}"))
            except Exception as e:
                print(f"  Warning: {name} failed for {img_path.name}: {e}")

    print(f"Total samples after augmentation: {len(augmented)}")

    # Shuffle and split
    random.shuffle(augmented)
    split_idx = int(len(augmented) * train_split)
    train_samples = augmented[:split_idx]
    val_samples = augmented[split_idx:]

    # Save to output directory
    print("\nSaving dataset...")
    for split, samples in [("train", train_samples), ("val", val_samples)]:
        for img, boxes, name in tqdm(samples, desc=f"Saving {split}"):
            img_out = f"{output_dir}/images/{split}/{name}.jpg"
            lbl_out = f"{output_dir}/labels/{split}/{name}.txt"
            cv2.imwrite(img_out, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            save_yolo_label(lbl_out, boxes)

    # Save data.yaml
    yaml_content = f"""# Sand Mining Detection Dataset
# Author: Olaniyan Peter Oluwashina
# Generated by augment_dataset.py

path: {Path(output_dir).absolute()}
train: images/train
val: images/val

nc: 3
names: ['dredger', 'cluster_of_dredgers', 'others']
"""
    with open(f"{output_dir}/data.yaml", 'w') as f:
        f.write(yaml_content)

    stats = {
        "original_pairs": len(pairs),
        "total_augmented": len(augmented),
        "train": len(train_samples),
        "val": len(val_samples),
    }

    print(f"\n{'='*50}")
    print(f"AUGMENTATION COMPLETE")
    print(f"Original pairs:    {stats['original_pairs']}")
    print(f"Total augmented:   {stats['total_augmented']}")
    print(f"Training samples:  {stats['train']}")
    print(f"Validation samples:{stats['val']}")
    print(f"data.yaml saved to: {output_dir}/data.yaml")
    print(f"{'='*50}")
    print(f"\nNEXT STEP: Train YOLOv5s")
    print(f"python train.py --img 640 --batch 8 --epochs 30 \\")
    print(f"    --data {output_dir}/data.yaml \\")
    print(f"    --cfg yolov5s.yaml --weights yolov5s.pt")

    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Augment annotated sand mining dataset for YOLOv5s training"
    )
    parser.add_argument(
        "--input_dir", type=str, required=True,
        help="Directory containing annotated images and YOLO TXT labels"
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Output directory for augmented, organised dataset"
    )
    parser.add_argument(
        "--factor", type=int, default=7,
        help="Number of augmented copies per original image (max 6, default 7 includes original)"
    )
    parser.add_argument(
        "--split", type=float, default=0.8,
        help="Train/validation split fraction (default: 0.8)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    args = parser.parse_args()

    augment_dataset(
        args.input_dir,
        args.output_dir,
        args.factor,
        args.split,
        args.seed
    )

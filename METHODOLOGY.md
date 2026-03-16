# Dataset Construction Guide

## Overview

This guide explains how to construct the sand mining detection dataset from scratch using entirely free tools. The same methodology can be applied to any riverine or coastal region globally.

---

## Tools Required (All Free)

| Tool | Purpose | Download |
|---|---|---|
| Google Earth Pro | Satellite imagery | earth.google.com/about/versions/#earth-pro |
| OBS Studio | Screen recording | obsproject.com |
| LabelImg | Image annotation | github.com/tzutalin/labelImg |
| Python + OpenCV | Frame extraction | python.org |

---

## Step 1 — Identify Target Sites

Before recording, identify known or suspected dredging activity locations:

**Sources for VMD sites:**
- Smigaj et al. (2022) — published dredging location coordinates
- Kumar et al. (2024) — VMD dredging activity maps
- MONRE Vietnam environmental reports
- Google Earth Pro historical imagery — look for vessel clustering patterns on main channels

**Key VMD channels to examine:**
- Tien River (Sông Tiền)
- Hau River (Sông Hậu)
- Co Chien River
- Ham Luong River
- Tributaries in An Giang, Dong Thap, and Vinh Long provinces

---

## Step 2 — Configure Google Earth Pro

1. Open Google Earth Pro
2. Navigate to target site coordinates
3. Set altitude to approximately 500–2,000 metres for optimal vessel visibility
4. Use the time slider (View → Historical Imagery) to access multi-year archive
5. Check multiple time periods — dredging activity varies seasonally

**Recommended settings:**
- Imagery: High resolution (Google default)
- Terrain: Off (reduces visual complexity)
- Labels: Off (cleaner annotation images)

---

## Step 3 — Record Screen Videos

1. Start OBS Studio (or QuickTime on Mac)
2. Set recording to Full HD (1920×1080)
3. Navigate to target site in Google Earth Pro
4. Start recording
5. Slowly pan across the site — movement speed should allow at least 3–5 clear frames per vessel sighting
6. Include multiple passes at different zoom levels
7. Stop recording — save as MP4
8. Name files sequentially: `video1.mp4`, `video2.mp4`, etc.

**Target:** Minimum 15–20 recordings across geographically distributed sites before training

---

## Step 4 — Extract Frames

```bash
python scripts/extract_frames.py \
    --video_dir raw_videos/ \
    --output_dir extracted_frames/ \
    --interval 5
```

Or use the notebook: `notebooks/01_DATA_GENERATION.ipynb`

The script extracts one frame every 5 seconds from each video.

**Output:** JPEG frames saved to `extracted_frames/`

---

## Step 5 — Install and Configure LabelImg

```bash
pip install labelImg
labelImg
```

**Configuration in LabelImg:**
1. Click **Open Dir** → navigate to `extracted_frames/`
2. Click **Change Save Dir** → navigate to `annotated_dataset/`
3. Click the format button → switch to **YOLO** format
4. Create class list file `predefined_classes.txt`:
```
dredger
cluster_of_dredgers
others
```

---

## Step 6 — Annotate Frames

**Keyboard shortcuts:**
- `W` — draw bounding box
- `D` — next image
- `A` — previous image
- `Ctrl+S` — save annotation
- `Del` — delete selected box

**Annotation guidelines:**

### dredger
- Draw tight bounding box around entire vessel including any attached equipment
- Include suction pipe if visible
- Minimum confidence: vessel must be clearly identifiable as a dredger

### cluster_of_dredgers  
- Draw single bounding box encompassing the entire cluster
- Use when two or more dredgers are in close proximity (within ~2 vessel lengths)
- Do not annotate individual vessels within a cluster separately

### others
- Draw tight bounding box around any non-mining watercraft
- Include fishing boats, transport barges, speed boats
- Do not annotate vessels that are ambiguous between dredger and others

**Skip frames that contain:**
- No identifiable vessels
- Excessive cloud cover or glare
- Blur from screen recording
- Water only with no vessels

**Target:** Minimum 150 annotated frames before training

---

## Step 7 — Verify Annotations

Check annotation quality before augmentation:

```python
import os

images_dir = 'annotated_dataset/'
image_files = set(f.replace('.jpg','') for f in os.listdir(images_dir) if f.endswith('.jpg'))
label_files = set(f.replace('.txt','') for f in os.listdir(images_dir) if f.endswith('.txt'))

missing_labels = image_files - label_files
missing_images = label_files - image_files

print(f"Images without labels: {len(missing_labels)}")
print(f"Labels without images: {len(missing_images)}")
print(f"Matched pairs: {len(image_files & label_files)}")
```

---

## Step 8 — Augment Dataset

```bash
python scripts/augment_dataset.py \
    --input_dir annotated_dataset/ \
    --output_dir augmented_dataset/ \
    --factor 7
```

This applies 6 geometric transformations (rotation 90°/180°/270°, horizontal flip, vertical flip, both flips, brightness adjustment) creating 7 augmented copies of each annotated frame.

---

## Step 9 — Organise for Training

The augmented dataset should be organised as:
```
augmented_dataset/
├── images/
│   ├── train/    ← 80% of frames
│   └── val/      ← 20% of frames
└── labels/
    ├── train/    ← corresponding YOLO TXT files
    └── val/      ← corresponding YOLO TXT files
```

The augmentation script handles this split automatically.

---

## Dataset Statistics (Study Reference)

| Metric | Value |
|---|---|
| Videos recorded | 116 |
| Raw frames extracted | 1,529 |
| Frames retained after filtering | 110 (7.2%) |
| Base annotation instances | 489 |
| Augmented instances | 3,912 |
| Augmented frames | 880 |
| Training frames | 704 (80%) |
| Validation frames | 176 (20%) |
| Image resolution | 1920×1080 px |

---

## Requesting the Original Dataset

The annotated dataset from the published study is available upon reasonable request.

**Contact:** excelengineer12@yahoo.com  
**Subject line:** Sand Mining Dataset Request — [Your Institution]

Please include a brief description of your intended use.

---

*This methodology can be adapted for any geographic context where vessel detection from satellite imagery is required.*

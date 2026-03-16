# Methodology Documentation

## Overview

This document describes the complete methodology used in the sand mining detection study, providing sufficient detail for independent replication.

---

## 1. Data Collection

### 1.1 Study Area
The Vietnamese Mekong Delta (VMD), located between 9°N–11°N and 104°E–107°E, spanning approximately 39,000 km². Target sites were identified from published NOAA and academic reports of known dredging activity.

### 1.2 Google Earth Pro Screen Recording
- **Software:** Google Earth Pro Version 7.3.4 (free download: earth.google.com)
- **Method:** Navigate to VMD dredging hotspot, start screen recording, slowly pan across the site
- **Altitude:** Consistent altitude maintained across all recordings for comparable resolution
- **Format:** MP4, Full HD (1920×1080 pixels)
- **Naming convention:** video1.mp4 through video116.mp4
- **Total recordings:** 116 screen-captured video sequences

### 1.3 Frame Extraction
```python
import cv2
import os

def video_to_frames(input_video, output_folder, interval_seconds, start_frame_count):
    video = cv2.VideoCapture(input_video)
    fps = video.get(cv2.CAP_PROP_FPS)
    frames_to_skip = int(fps * interval_seconds)  # 5-second interval
    
    success, image = video.read()
    count = 0
    frame_count = start_frame_count
    
    while success:
        if count % frames_to_skip == 0:
            frame_filename = f"{output_folder}/frame_{frame_count}.jpg"
            cv2.imwrite(frame_filename, image)
            frame_count += 1
        success, image = video.read()
        count += 1
    
    return frame_count
```

**Result:** 1,529 raw frames extracted at 5-second intervals

### 1.4 Frame Filtering
Manual review retained 110 frames (7.2% retention rate) meeting all criteria:
- Minimum image clarity (no blur or glare)
- No excessive cloud obstruction
- Presence of at least one annotatable object instance

---

## 2. Annotation

### 2.1 Tool
**LabelImg** (Tzutalin, 2015) — https://github.com/tzutalin/labelImg

### 2.2 Class Definitions

| Class ID | Name | Definition |
|---|---|---|
| 0 | `dredger` | Individual sand extraction vessel (suction dredger, mechanical excavator barge) |
| 1 | `cluster_of_dredgers` | Two or more dredging units in close spatial proximity |
| 2 | `others` | Any watercraft not engaged in sand extraction (fishing boats, transport vessels) |

### 2.3 Annotation Format
- Primary format: **Pascal VOC (XML)** for Faster R-CNN and SSD
- Converted format: **YOLO TXT** for YOLOv5s training

### 2.4 Coordinate Conversion (YOLO to Absolute Pixels)
```python
image_width = 1920
image_height = 1080

x_min = int((x_center - width/2)  * image_width)
y_min = int((y_center - height/2) * image_height)
x_max = int((x_center + width/2)  * image_width)
y_max = int((y_center + height/2) * image_height)
```

**Result:** 489 labelled instances across 110 frames

---

## 3. Data Augmentation

### 3.1 Transformations Applied
All six transformations applied using OpenCV and NumPy without external augmentation libraries:

```python
import cv2
import numpy as np

# 1. Rotation (90°, 180°, 270°)
def rotate_image(image, angle):
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, M, (w, h)), M

# 2. Horizontal flip
flipped_h = cv2.flip(image, 1)
# bbox: [w - xmax, ymin, w - xmin, ymax]

# 3. Vertical flip
flipped_v = cv2.flip(image, 0)
# bbox: [xmin, h - ymax, xmax, h - ymin]

# 4. Both flips
flipped_both = cv2.flip(image, -1)
# bbox: [w - xmax, h - ymax, w - xmin, h - ymin]

# 5. Brightness adjustment (HSV scaling)
def adjust_brightness(image, factor):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float64)
    hsv[:,:,1] = np.clip(hsv[:,:,1] * factor, 0, 255)
    hsv[:,:,2] = np.clip(hsv[:,:,2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
```

### 3.2 Class Weight Adjustment
Applied during training to address class imbalance:

```python
# Weights: [dredger, cluster_of_dredgers, others]
# Higher weight = penalise misclassification more heavily
class_weights = torch.tensor([1.0, 0.477, 3.625]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

**Result:** 3,912 labelled instances across 880 frames (8× expansion)

### 3.3 Train/Validation Split
```python
import random
random.shuffle(image_files)
train_percentage = 0.8
# Result: 704 training frames / 176 validation frames
```

---

## 4. Model Training

### 4.1 YOLOv5s
See [docs/TRAINING.md](TRAINING.md) for full YOLOv5s training guide.

**Baseline command:**
```bash
python train.py --img 640 --batch 8 --epochs 30 \
    --data peter.yaml --cfg yolov5s.yaml \
    --weights yolov5s.pt --name yolov5_baseline
```

**Optimised command:**
```bash
python train.py --img 1024 --batch 8 --epochs 40 \
    --data peter.yaml --cfg yolov5s.yaml \
    --weights yolov5s.pt --name yolov5_optimised \
    --hyp yp_peter.custom.yaml
```

### 4.2 Faster R-CNN† (ResNet-50 Classifier)
> **Important:** This implementation uses ResNet-50 as a classification backbone, not the full Faster R-CNN region-proposal detection pipeline.

```python
from torchvision import models
import torch.nn as nn

# Load pretrained ResNet-50
weights = models.ResNet50_Weights.IMAGENET1K_V2
model = models.resnet50(weights=weights)

# Replace final layer for 3-class classification
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 3)

# Training
optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
criterion = nn.CrossEntropyLoss(weight=torch.tensor([0.477, 1.0, 3.625]).to(device))
```

### 4.3 SSDLite320 MobileNetV3 Large
```python
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights
)
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
```

---

## 5. Evaluation

### 5.1 YOLOv5s Evaluation
YOLOv5s metrics computed natively by the YOLOv5 evaluation framework at IoU threshold 0.5:
```bash
python val.py --weights runs/train/yolov5_optimised/weights/best.pt \
    --data peter.yaml --img 1024
```

### 5.2 Faster R-CNN† and SSD Evaluation
```python
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score
)

# Collect predictions
true_labels, pred_labels = [], []
with torch.no_grad():
    for inputs, labels in val_loader:
        outputs = model(inputs.to(device))
        _, preds = torch.max(outputs, 1)
        true_labels.extend(labels.cpu().numpy())
        pred_labels.extend(preds.cpu().numpy())

# Compute metrics
cm = confusion_matrix(true_labels, pred_labels)
cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
report = classification_report(true_labels, pred_labels,
                               target_names=['dredger','cluster_of_dredgers','others'])
```

---

## 6. Reproducibility Notes

- All random operations use Python `random.shuffle` with no fixed seed — results may vary slightly between runs
- YOLOv5s IoU threshold set to 0.20 (lower than default 0.45) to accommodate screen-captured imagery quality
- Image resolution fixed at 1920×1080 in coordinate conversion — ensure consistent with your capture settings
- Early stopping patience for Faster R-CNN† and SSD set to 3 epochs — may terminate before full convergence on small datasets

---

*For questions about replication, contact: excelengineer12@yahoo.com*

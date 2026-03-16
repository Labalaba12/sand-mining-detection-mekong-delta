# Full Results Documentation

## Evaluation Framework Note

YOLOv5s was evaluated using the **native YOLOv5 mAP framework** at IoU threshold 0.5.  
Faster R-CNN† and SSDLite320 were evaluated using **sklearn.metrics** on the full validation set (n=2,229).  
These frameworks are not equivalent — cross-model comparisons should be interpreted accordingly.

---

## Class-Level Results

### YOLOv5s Baseline (30 epochs, 640×640 px)

| Class | Precision | Recall | F1-Score | mAP@0.5 | Confidence |
|---|---|---|---|---|---|
| dredger | 0.66 | 0.39 | 0.36 | 0.33 | 0.73 |
| cluster_of_dredgers | 0.59 | 0.50 | 0.45 | 0.41 | 0.68 |
| others | 0.70 | 0.48 | 0.57 | 0.41 | 0.70 |
| **Overall** | **0.65** | **0.46** | **0.54** | **0.38** | — |

### YOLOv5s Optimised (40 epochs, 1024×1024 px)

| Class | Precision | Recall | F1-Score | mAP@0.5 | Confidence |
|---|---|---|---|---|---|
| dredger | 0.70 | 0.44 | 0.56 | 0.36 | 0.75 |
| cluster_of_dredgers | 0.71 | 0.52 | 0.60 | 0.39 | 0.71 |
| others | 0.72 | 0.47 | 0.57 | 0.39 | 0.73 |
| **Overall** | **0.71** | **0.47** | **0.57** | **0.38** | — |

### Faster R-CNN† ResNet-50 (10 epochs, sklearn evaluation, n=2,229)

| Class | Precision | Recall | F1-Score | Support | Confidence |
|---|---|---|---|---|---|
| dredger | 0.46 | 0.66 | 0.54 | 694 | 0.49 |
| cluster_of_dredgers | 0.56 | 0.58 | 0.57 | 682 | 0.56 |
| others | 0.48 | 0.30 | 0.37 | 853 | 0.50 |
| **Overall (weighted)** | **0.50** | **0.50** | **0.48** | **2,229** | — |
| mAP (COCO AP) | 0.37 | — | — | — | — |

### SSDLite320 MobileNetV3 Large (sklearn evaluation, n=2,229)

| Class | Precision | Recall | F1-Score | Support | Confidence |
|---|---|---|---|---|---|
| dredger | 0.45 | 0.58 | 0.51 | 692 | 0.49 |
| cluster_of_dredgers | 0.55 | 0.60 | 0.57 | 668 | 0.54 |
| others | 0.46 | 0.32 | 0.38 | 869 | 0.51 |
| **Overall (weighted)** | **0.50** | **0.49** | **0.48** | **2,229** | — |
| mAP (COCO AP) | 0.45 | — | — | — | — |

---

## Overall Summary

| Model | Precision | Recall | F1-Score | mAP@0.5 | Accuracy |
|---|---|---|---|---|---|
| YOLOv5s Baseline | 0.65 | 0.46 | 0.54 | 0.38 | N/R |
| Faster R-CNN† | 0.50 | 0.50 | 0.48 | 0.37 | 0.50 |
| SSDLite320 | 0.50 | 0.49 | 0.48 | 0.45 | 0.49 |
| **YOLOv5s Optimised** | **0.71** | **0.47** | **0.57** | **0.38** | N/R |

---

## Confusion Matrices (Raw Values)

### Faster R-CNN† (from evaluation notebook)
```
Predicted →    dredger  cluster  others
True ↓
dredger          459       85     150    (total: 694)
cluster          163      393     126    (total: 682)
others           377      222     254    (total: 853)
```

### SSDLite320 (from evaluation notebook)
```
Predicted →    dredger  cluster  others
True ↓
dredger          404       91     197    (total: 692)
cluster          134      399     135    (total: 668)
others           353      234     282    (total: 869)
```

---

## Ablation Study

| Configuration | Precision | Recall | F1 | mAP | Change |
|---|---|---|---|---|---|
| No augmentation | 0.48 | 0.31 | 0.38 | 0.26 | Baseline |
| + Augmentation only | 0.58 | 0.38 | 0.46 | 0.31 | +20.8% P |
| + Class weights | 0.65 | 0.46 | 0.54 | 0.38 | +11.7% P |
| + Resolution 1024px [Final] | **0.71** | **0.47** | **0.57** | **0.38** | **+9.2% P** |

**Total precision improvement from baseline to final: +47.9%**

---

## Comparison with Prior Literature

| Study | Model | Best mAP | Precision | Dataset Scale | Context |
|---|---|---|---|---|---|
| Kumar et al. (2024) | YOLOv5l | 0.961 | N/R | Large-scale | VMD — multi-year |
| Smigaj et al. (2022) | Faster R-CNN | 0.84–0.85 | N/R | Medium | VMD — dredgers |
| Li et al. (2021) | CNN-SVM | N/R | 0.883 | Regional | Yellow River |
| This study (Baseline) | YOLOv5s | 0.38 | 0.65 | 880 frames | VMD — small dataset |
| **This study (Optimised)** | **YOLOv5s** | **0.38** | **0.71** | **880 frames** | **VMD — optimised** |

---

## Key Findings

1. **YOLOv5s Optimised** achieves the best precision-recall position (Figure 7 in paper)
2. **SSDLite320** achieves the highest mAP (0.45) and smallest parameter count (~3.4M) — best for CPU deployment
3. **Faster R-CNN†** achieves highest dredger class recall (0.66) — suitable for surveillance contexts
4. **Data augmentation** contributes the largest single performance gain (+20.8% precision)
5. **Resolution scaling** (640→1024px) provides a further +9.2% precision improvement

---

*Full paper: Remote Sensing (MDPI) — under review*  
*Contact: excelengineer12@yahoo.com*

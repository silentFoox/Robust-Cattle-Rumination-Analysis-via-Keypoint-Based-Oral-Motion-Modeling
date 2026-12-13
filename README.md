# Robust cattle rumination analysis via keypoint-based oral motion modeling

We estimate chewing counts and rumination duration from single-view video by combining eight distances between seven mouth keypoints. Each distance is weighted by the confidence scores of its two endpoints.

## Video results

We calculated relative errors for each video and averaged them within each set.

| Evaluation set | Videos | Chewing count error ↓ | Rumination duration error ↓ |
| :--- | ---: | ---: | ---: |
| In-domain | 20 | **3.01%** | 1.26% |
| External (out-of-distribution) | 10 | **3.09%** | 2.91% |

## Chewing count ablations

| Keypoint pairs | In-domain error ↓ | External error ↓ |
| :--- | ---: | ---: |
| Single pair | 3.59% | 4.48% |
| Four-pair fusion | 3.28% | 3.61% |
| **Eight-pair fusion** | **3.01%** | **3.09%** |

With all eight pairs fixed, horizontal flip fusion reduced the mean chewing count error on external videos from **7.51% to 3.09%**.

## Keypoint detection on 320 test images

| RTMPose configuration | mAP ↑ | AR ↑ | Parameters | GFLOPs |
| :--- | ---: | ---: | ---: | ---: |
| Baseline | 63.08% | 68.63% | 5.222M | 0.663 |
| SCRC-ResBlock only | 64.61% | 69.81% | 4.513M | 0.642 |
| SLSKBlock only | 63.97% | 69.09% | 5.223M | 0.663 |
| **SCRC-ResBlock + SLSKBlock** | **65.21%** | **69.94%** | 4.514M | 0.642 |

## Code

This repository contains the [core modules](Code/cattle_motion_core/) without training scripts or model weights.

To count chews from an MMPose prediction file, run this example from the repository root with NumPy and SciPy.

```python
from Code.cattle_motion_core.sequence import count, extract

values, weights, _, _ = extract("prediction.json")
print(count(values, weights))
```

## Dataset

The dataset on Mendeley Data contains **3,200 images** with COCO-style keypoint annotations (2,560 training, 320 validation and 320 test images).

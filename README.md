# Robust cattle rumination analysis via keypoint-based oral motion modeling

We model cattle mouth motion in single-view videos using seven keypoints. We combine eight pairwise distances into a single signal, weighting each distance by the confidence scores of its two endpoints.

[Core code](Code/cattle_motion_core/)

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
| **SCRC-ResBlock + SLSKBlock** | **65.44%** | **69.94%** | 4.514M | 0.642 |

## Dataset

The dataset on Mendeley Data contains **3,200 images** with COCO-style keypoint annotations (2,560 training, 320 validation and 320 test images).

# Robust cattle rumination analysis via keypoint-based oral motion modeling

We track seven mouth keypoints in single-view videos of ruminating cattle. We use keypoint confidence scores to combine eight pairwise distances into a single signal for counting chews.

The [core modules](Code/cattle_motion_core/) cover keypoint detection, horizontal-flip prediction fusion and chewing counts. Training scripts and model weights are not included.

## Count chews from keypoint predictions

Run this example from the repository root with NumPy and SciPy. Supply an MMPose prediction file with frames in chronological order under `instance_info`.

```python
from Code.cattle_motion_core.sequence import count, extract

values, weights, _, _ = extract("prediction.json")
print(count(values, weights))
```

## Dataset

The dataset is stored separately on Mendeley Data. It includes 3,200 images with COCO-style keypoint annotations (2,560 training, 320 validation and 320 test images).

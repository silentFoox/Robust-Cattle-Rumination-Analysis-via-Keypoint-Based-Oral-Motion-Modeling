# Parser expression adapted from MMPose; copyright (c) OpenMMLab.
"""Visibility-based weights for cattle mouth keypoint training.

Raw COCO v=0/1/2 -> stored v=0/0.5/2 -> initial weights=0/0.5/1.
Offline preprocessing replaces v=1; Cattle7Dataset inherits MMPose's
BaseCocoStyleDataset parser, which applies float32 ``minimum(1, v)``.
These utilities do not synthesize coordinates or perform online completion.
SimCCLabel retains weight 0.5, skips target generation below 0.5, and masks
entirely out-of-range Gaussian targets. These are therefore INITIAL weights.
GenerateTarget uses ``use_dataset_keypoint_weights=False`` in this setup;
KLDiscretLoss uses the downstream target weights. Neither is reimplemented.
"""

from typing import Any

import numpy as np


SELECTED_OCCLUDED_WEIGHT = 0.5


def encode_training_visibility(
    raw_visibility: Any,
    occluded_weight: float = SELECTED_OCCLUDED_WEIGHT,
) -> np.ndarray:
    """Copy raw COCO v=0/1/2 and replace only v=1 with a chosen weight.

    Returns float32 with the input shape, without modifying coordinates or the
    input array. The default occluded-point weight is 0.5. Values below 0.5
    cause the MMPose SimCC codec to skip Gaussian target generation.
    """
    values = np.asarray(raw_visibility)
    if not np.all(np.isin(values, (0, 1, 2))):
        raise ValueError("raw_visibility must contain only COCO values 0, 1, 2")
    weight = float(occluded_weight)
    if not np.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise ValueError("occluded_weight must be finite and between 0 and 1")
    encoded = values.astype(np.float32, copy=True)
    encoded[values == 1] = weight
    return encoded


def parse_keypoint_weights(encoded_visibility: Any) -> np.ndarray:
    """Apply the standard dataset parser's float32 ``minimum(1, v)``.

    Accepts already-derived values such as 0, 0.5, 2. Raw 1 is mapped to 1,
    NOT silently reweighted; use encode_training_visibility first for raw COCO.
    """
    values = np.asarray(encoded_visibility, dtype=np.float32)
    if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 2)):
        raise ValueError("encoded visibility must be finite and between 0 and 2")
    # The dataset always uses arrays; keep the same dtype for scalar utility
    # inputs too (older NumPy versions promote scalar minimum results).
    return np.asarray(np.minimum(1, values), dtype=np.float32)


def training_keypoint_weights(
    raw_visibility: Any,
    occluded_weight: float = SELECTED_OCCLUDED_WEIGHT,
) -> np.ndarray:
    """Compose offline conversion and dataset parsing for raw COCO flags."""
    return parse_keypoint_weights(
        encode_training_visibility(raw_visibility, occluded_weight)
    )

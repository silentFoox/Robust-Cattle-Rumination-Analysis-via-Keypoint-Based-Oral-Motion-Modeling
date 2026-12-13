# Adapted from MMPose. Copyright (c) OpenMMLab. All rights reserved.
"""Standard horizontal-flip test-time fusion of seven-point SimCC responses.

The operations follow ``flip_vectors`` in MMPose ``models/utils/tta.py`` and
``RTMCCHead.predict`` in ``models/heads/coord_cls_heads/rtmcc_head.py``.
Seven-point correspondence is defined by ``Cattle7Dataset``.

Inputs are the head responses for the original and horizontally flipped images.
Fusion averages aligned SimCC responses before decoding, not decoded coordinates.
These functions do not perform image inference or temporal interpolation.
"""

from typing import Sequence, Tuple

import torch
from torch import Tensor


CATTLE_FLIP_INDICES = (3, 4, 5, 0, 1, 2, 6)


def _validate_pair(x: Tensor, y: Tensor, flip_indices: Sequence[int]) -> list:
    if not isinstance(x, Tensor) or not isinstance(y, Tensor):
        raise TypeError("SimCC responses must be torch tensors")
    if x.ndim != 3 or y.ndim != 3:
        raise ValueError("SimCC responses must have shape (batch, keypoints, bins)")
    if x.shape[:2] != y.shape[:2] or x.shape[1] == 0:
        raise ValueError("x/y responses must share a nonempty keypoint dimension")
    if x.shape[-1] == 0 or y.shape[-1] == 0:
        raise ValueError("SimCC bin dimensions must be nonempty")
    if not torch.is_floating_point(x) or not torch.is_floating_point(y):
        raise TypeError("SimCC responses must have floating-point dtype")
    indices = list(flip_indices)
    if any(not isinstance(index, int) or isinstance(index, bool) for index in indices):
        raise ValueError("flip_indices must contain integer keypoint indices")
    if sorted(indices) != list(range(x.shape[1])):
        raise ValueError("flip_indices must be a permutation of the keypoint indices")
    return indices


def flip_simcc_vectors(
    x: Tensor,
    y: Tensor,
    flip_indices: Sequence[int] = CATTLE_FLIP_INDICES,
) -> Tuple[Tensor, Tensor]:
    """Align flipped-image responses: reverse x bins and swap point identities.

    x has shape ``(B, K, Wx)`` and y has shape ``(B, K, Wy)``. Only x's bin
    dimension is reversed; y's bin order is unchanged. Inputs are not mutated.
    """
    indices = _validate_pair(x, y, flip_indices)
    return x[:, indices].flip(-1), y[:, indices]


def fuse_flip_simcc(
    original_x: Tensor,
    original_y: Tensor,
    flipped_x: Tensor,
    flipped_y: Tensor,
    flip_indices: Sequence[int] = CATTLE_FLIP_INDICES,
) -> Tuple[Tensor, Tensor]:
    """Return ``0.5 * (original + aligned_flipped)`` for each SimCC axis.

    Equivalent to the MMPose RTMCCHead.predict flip-test branch, without
    running its forward passes or decode. Raw responses remain raw responses.
    """
    _validate_pair(original_x, original_y, flip_indices)
    aligned_x, aligned_y = flip_simcc_vectors(flipped_x, flipped_y, flip_indices)
    for original, flipped in ((original_x, flipped_x), (original_y, flipped_y)):
        if original.shape != flipped.shape:
            raise ValueError("original/flipped responses must have matching shapes")
        if original.dtype != flipped.dtype or original.device != flipped.device:
            raise ValueError("original/flipped responses must share dtype and device")
    return (original_x + aligned_x) * 0.5, (original_y + aligned_y) * 0.5

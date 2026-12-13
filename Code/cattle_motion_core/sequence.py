"""Seven-keypoint / eight-distance mouth-motion sequence processing.

The counter counts positive peaks, not alternating peak/valley pairs.
Missing/rejected frames are removed, never interpolated or peak-completed.
Only NumPy/SciPy and the standard library are required; no model/GT is loaded.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
from scipy.signal import find_peaks


KEYPOINT_NAMES = (
    "left_nostril", "left_lip", "left_chin", "right_nostril",
    "right_lip", "right_chin", "nose",
)
# Every endpoint is a zero-based keypoint-array index (not a one-based ID).
EIGHT_PAIRS = (
    (0, 2), (1, 2), (3, 5), (4, 5),
    (0, 5), (2, 6), (5, 6), (2, 3),
)
PAIR_NAMES = tuple(f"{KEYPOINT_NAMES[a]}-{KEYPOINT_NAMES[b]}" for a, b in EIGHT_PAIRS)
ALL_PAIR_INDICES = tuple(range(8))
# These are zero-based DISTANCE COLUMNS, not keypoint IDs. The four
# pairs are (1,2), (2,6), (5,6), (2,3); they are NOT a complete mirror group.
FOUR_PAIR_INDICES = (1, 5, 6, 7)
JUMP_THRESHOLD = 600.0
DISTANCE = 16
COEFFICIENT = -0.25
SMOOTHING_WINDOW = 3
ENVELOPE_WINDOW = 50
ENVELOPE_LOW_RATIO = 0.4
MIN_REST_FRAMES = 30


@dataclass(frozen=True)
class PairSequence:
    """Distances/confidences plus bookkeeping on the compressed frame axis."""

    values: np.ndarray
    weights: np.ndarray
    source_frame_indices: np.ndarray
    source_frame_count: int
    empty_frames: int
    rejected_frames: int


def pair_features(keypoints: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return rounded XY distances and sqrt(endpoint-score products).

    Scores are clipped below zero, but deliberately not capped at one.
    Additional coordinate dimensions are ignored.
    """
    keypoints = np.asarray(keypoints, dtype=np.float64)
    scores = np.maximum(np.asarray(scores, dtype=np.float64), 0.0)
    row = np.asarray([
        np.linalg.norm(keypoints[first, :2] - keypoints[second, :2])
        for first, second in EIGHT_PAIRS
    ])
    row = np.round(row, 2)
    weights = np.asarray([
        math.sqrt(float(scores[first] * scores[second]))
        for first, second in EIGHT_PAIRS
    ])
    return row, weights


def extract_frames(frames: Iterable[Mapping], *, jump_threshold: float = JUMP_THRESHOLD) -> PairSequence:
    """Extract from MMPose ``instance_info`` records in their existing order.

    Only each frame's first instance is used. The jump gate compares the sums
    of ALL eight rounded distances against the last ACCEPTED frame, even for
    subsequent four-pair fusion. Exactly 600 is accepted; only >600 is rejected.
    ``source_frame_indices`` are input-list positions, not JSON ``frame_id``.
    An all-empty input returns (0,8) arrays; fusion requires nonempty data.
    """
    values, weights, indices = [], [], []
    previous = None
    empty = rejected = total = 0
    for index, frame in enumerate(frames):
        total += 1
        if not frame["instances"]:
            empty += 1
            continue
        instance = frame["instances"][0]
        keypoints = np.asarray(instance["keypoints"], dtype=np.float64)
        scores = np.maximum(np.asarray(instance["keypoint_scores"], dtype=np.float64), 0.0)
        row = np.round(np.asarray([
            np.linalg.norm(keypoints[first, :2] - keypoints[second, :2])
            for first, second in EIGHT_PAIRS
        ]), 2)
        if previous is not None and abs(float(row.sum() - previous.sum())) > jump_threshold:
            rejected += 1
            continue
        # Only accepted frames reach pair-weight computation.
        pair_weights = np.asarray([
            math.sqrt(float(scores[first] * scores[second]))
            for first, second in EIGHT_PAIRS
        ])
        values.append(row)
        weights.append(pair_weights)
        indices.append(index)
        previous = row
    return PairSequence(
        np.asarray(values, dtype=np.float64).reshape(-1, 8),
        np.asarray(weights, dtype=np.float64).reshape(-1, 8),
        np.asarray(indices, dtype=np.int64), total, empty, rejected,
    )


def extract(path: str | Path) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Read JSON and return ``(values, weights, empty, rejected)``."""
    with Path(path).open(encoding="utf-8") as handle:
        result = extract_frames(json.load(handle)["instance_info"])
    return result.values, result.weights, result.empty_frames, result.rejected_frames


def fuse_signal(
    values: np.ndarray, weights: np.ndarray,
    columns: tuple[int, ...] | None = ALL_PAIR_INDICES,
) -> np.ndarray:
    """Per-pair median/MAD normalization, confidence fusion, then mean3.

    Scale falls back to population std, then 1; zero confidence yields zero.
    ``np.convolve(..., mode='same')`` uses zero-padding at edges.
    For one/two input rows its output has length three.
    No further outlier filtering, band weighting or frequency fitting is used.
    ``columns=None`` is reserved for duration estimation, which
    does not advanced-index the full matrix (see ``fuse_duration_signal``).
    """
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 8 or weights.shape != values.shape:
        raise ValueError("values and weights must have matching (frames, 8) shapes")
    if not len(values):
        raise ValueError("at least one accepted frame is required")
    selected, confidence = values, weights
    if columns is not None:
        columns = tuple(columns)
        if not columns or any(index not in ALL_PAIR_INDICES for index in columns):
            raise ValueError("columns must contain zero-based distance indices in 0..7")
        selected = values[:, columns]
        confidence = weights[:, columns]
    center = np.median(selected, axis=0)
    mad = np.median(np.abs(selected - center), axis=0)
    scale = 1.4826 * mad
    fallback = np.std(selected, axis=0)
    scale = np.where(scale > 1e-8, scale, fallback)
    scale = np.where(scale > 1e-8, scale, 1.0)
    normalized = (selected - center) / scale
    denominator = np.maximum(confidence.sum(axis=1), 1e-8)
    signal = (normalized * confidence).sum(axis=1) / denominator
    return np.convolve(signal, np.ones(SMOOTHING_WINDOW) / SMOOTHING_WINDOW, mode="same")


def fuse_duration_signal(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Full8 fusion with direct matrix reduction for duration estimation.

    Its formula is the same as the counter, but avoiding advanced indexing
    preserves floating-point summation order (differences otherwise ~1e-16).
    """
    return fuse_signal(values, weights, columns=None)


def peak_indices(
    signal: np.ndarray, *, distance: int = DISTANCE, coefficient: float = COEFFICIENT,
) -> tuple[np.ndarray, float]:
    """Return accepted positive-peak indices and their global height threshold.

    Indices use the compressed signal axis. SciPy excludes endpoints, accepts
    height equal to threshold, and enforces the minimum distance in frames.
    No prominence gate, valley gate or boundary peak repair is applied.
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1 or not len(signal):
        raise ValueError("signal must be a nonempty one-dimensional array")
    center = float(np.median(signal))
    mad = float(np.median(np.abs(signal - center)))
    scale = 1.4826 * mad
    if scale <= 1e-8:
        scale = float(np.std(signal))
    threshold = center + coefficient * scale
    return find_peaks(signal, distance=distance, height=threshold)[0], threshold


def count(
    values: np.ndarray, weights: np.ndarray,
    columns: tuple[int, ...] = ALL_PAIR_INDICES,
) -> int:
    """Count cycles using all eight pairs unless columns are supplied."""
    return int(len(peak_indices(fuse_signal(values, weights, columns))[0]))


def detect_rest_regions(signal: np.ndarray) -> tuple[list[tuple[int, int]], float]:
    """Detect low-envelope intervals on the fused/smoothed signal.

    At i, the envelope is max-min over [i-25,i+25), clipped at both edges.
    A rest region has envelope STRICTLY below mean(envelope)*0.4 for at least
    30 compressed frames. Returned intervals are [start,end), including a
    qualifying terminal region. A constant signal has threshold zero and
    therefore no rest region under the strict comparison.
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1 or not len(signal):
        raise ValueError("signal must be a nonempty one-dimensional array")
    half = ENVELOPE_WINDOW // 2
    envelope = np.zeros(len(signal), dtype=np.float64)
    for index in range(len(signal)):
        start = max(0, index - half)
        end = min(len(signal), index + half)
        segment = signal[start:end]
        envelope[index] = float(np.max(segment) - np.min(segment))
    threshold = float(np.mean(envelope) * ENVELOPE_LOW_RATIO)
    regions = []
    in_low = False
    low_start = 0
    for index, value in enumerate(envelope):
        if value < threshold and not in_low:
            in_low = True
            low_start = index
        elif value >= threshold and in_low:
            in_low = False
            if index - low_start >= MIN_REST_FRAMES:
                regions.append((low_start, index))
    if in_low and len(signal) - low_start >= MIN_REST_FRAMES:
        regions.append((low_start, len(signal)))
    return regions, threshold


def duration_seconds(signal: np.ndarray, fps: float) -> float:
    """Effective accepted-sample time minus detected rest; not raw wall time.

    Empty/rejected source frames are NOT restored. The caller supplies fps
    for converting the effective sequence length to seconds.
    """
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    regions, _ = detect_rest_regions(signal)
    return (len(signal) - sum(end - start for start, end in regions)) / fps

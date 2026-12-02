"""Turn a stream of sensor vectors into fixed-size feature rows for the model.

A single frame is a snapshot. A gesture is better described by a short stretch
of frames. This module does two jobs:

1. Windowing. It groups consecutive frames into overlapping windows (by
   default 10 frames, about 0.2 seconds at 50 Hz) and summarises each
   channel in the window with four numbers: mean, standard deviation,
   minimum and maximum. Twelve channels times four numbers gives 48
   features per window.

2. Normalization. Different channels have different ranges (flex is 0 to 1,
   gyro can be larger). The Normalizer learns each feature's average and
   spread from training data and rescales new data the same way, so no
   channel dominates just because its numbers are bigger.

This module works on plain lists of numbers. It does not know or care which
sensor produced them, which is the point of the SensorFrame design.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, Sequence

import numpy as np

DEFAULT_WINDOW_SIZE = 10
DEFAULT_WINDOW_STEP = 5
STATS = ("mean", "std", "min", "max")


def window_features(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    """Summarise one window of vectors as a single feature row.

    Args:
        vectors: The frames in the window, each a list of channel values.
            All must have the same number of channels.

    Returns:
        A 1-D array of length channels * 4, laid out as all channel means,
        then all standard deviations, then all minimums, then all maximums.
    """
    arr = np.asarray(vectors, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("window_features needs a non-empty list of equal-length vectors")
    return np.concatenate([arr.mean(axis=0), arr.std(axis=0), arr.min(axis=0), arr.max(axis=0)])


def feature_names(channel_names: Sequence[str]) -> list[str]:
    """Names for each feature column, for example "flex_thumb_mean"."""
    return [f"{ch}_{stat}" for stat in STATS for ch in channel_names]


def sliding_windows(
    items: Sequence, size: int = DEFAULT_WINDOW_SIZE, step: int = DEFAULT_WINDOW_STEP
) -> Iterator[Sequence]:
    """Yield overlapping slices of `items`, each `size` long, `step` apart."""
    if size < 1 or step < 1:
        raise ValueError("size and step must be at least 1")
    for start in range(0, len(items) - size + 1, step):
        yield items[start : start + size]


def majority_label(labels: Iterable[str]) -> str:
    """The most common label in a window. Ties go to the label seen last."""
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    best = max(counts.values())
    return [label for label in counts if counts[label] == best][-1]


def build_dataset(
    vectors: Sequence[Sequence[float]],
    labels: Sequence[str],
    size: int = DEFAULT_WINDOW_SIZE,
    step: int = DEFAULT_WINDOW_STEP,
) -> tuple[np.ndarray, np.ndarray]:
    """Turn a labelled recording into feature rows (X) and one label per row (y).

    Each window gets the label that appears most often inside it.
    """
    if len(vectors) != len(labels):
        raise ValueError("vectors and labels must be the same length")
    X, y = [], []
    for start in range(0, len(vectors) - size + 1, step):
        X.append(window_features(vectors[start : start + size]))
        y.append(majority_label(labels[start : start + size]))
    if not X:
        raise ValueError(f"Need at least {size} frames to make one window")
    return np.vstack(X), np.asarray(y)


@dataclass
class Normalizer:
    """Rescale each feature to average 0 and spread 1, using training statistics.

    Fit it once on training data, then apply the same transform to test data
    and live data. Stored as plain lists so it can be saved with the model.
    """

    mean: list[float] = field(default_factory=list)
    scale: list[float] = field(default_factory=list)

    def fit(self, X: np.ndarray) -> "Normalizer":
        X = np.asarray(X, dtype=float)
        std = X.std(axis=0)
        std[std < 1e-9] = 1.0  # a constant feature stays as is rather than dividing by zero
        self.mean = X.mean(axis=0).tolist()
        self.scale = std.tolist()
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.mean:
            raise RuntimeError("Normalizer.fit must be called before transform")
        return (np.asarray(X, dtype=float) - np.asarray(self.mean)) / np.asarray(self.scale)

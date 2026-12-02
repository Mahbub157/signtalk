"""Load the trained gesture model and use it to label windows of frames.

This file only reads the model that model/train.py saved. It never trains,
retrains or changes the model, and it does not import the training code.

The model was trained on synthetic data only. Its labels and confidences on
real signing are unknown, because no real sensor data exists yet.

Typical use:

    clf = Classifier.load()
    label, confidence = clf.predict(last_ten_frames)
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np

from signtalk.features import window_features
from signtalk.sensors.base import SensorFrame

DEFAULT_MODEL_PATH = Path("data/models/gesture_model.joblib")


class Classifier:
    """Wraps a saved model: one window of frames in, (label, confidence) out.

    Attributes:
        window_size: How many frames the model expects per window.
        window_step: How many frames apart windows were taken in training.
            A live loop can use this to decide how often to call predict().
        classes: Every label the model can return, including "TRANSITION".
        data_source: What the model was trained on. Currently "synthetic".
    """

    def __init__(self, artifact: dict) -> None:
        self._model = artifact["model"]
        self._normalizer = artifact["normalizer"]
        self.window_size: int = artifact["window_size"]
        self.window_step: int = artifact["window_step"]
        self.classes: list[str] = list(artifact["classes"])
        self.channel_count: int = len(artifact["channel_names"])
        self.data_source: str = artifact.get("data_source", "unknown")

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL_PATH) -> "Classifier":
        """Load a model saved by model/train.py."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"No trained model at {path}. Train one first with: "
                ".venv/bin/python -m signtalk.model.train"
            )
        return cls(joblib.load(path))

    def predict(self, frame_window: Sequence[SensorFrame | Sequence[float]]) -> tuple[str, float]:
        """Label one window of frames.

        Args:
            frame_window: Exactly `window_size` consecutive frames, oldest
                first. Each item can be a SensorFrame or a plain list of
                channel values.

        Returns:
            (label, confidence). Confidence is between 0 and 1: the share of
            the model's decision trees that voted for the label.
        """
        if len(frame_window) != self.window_size:
            raise ValueError(
                f"predict() needs exactly {self.window_size} frames, got {len(frame_window)}"
            )
        vectors = [f.vector if isinstance(f, SensorFrame) else tuple(f) for f in frame_window]
        if any(len(v) != self.channel_count for v in vectors):
            raise ValueError(f"Every frame must have {self.channel_count} channels")

        row = self._normalizer.transform(window_features(vectors)[np.newaxis, :])
        probabilities = self._model.predict_proba(row)[0]
        best = int(np.argmax(probabilities))
        return str(self._model.classes_[best]), float(probabilities[best])

"""Train the gesture classifier and report how accurate it is.

What it does, in order:
1. Records a labelled stream from the synthetic sensor for training.
2. Records a second, separate stream (different random seed) for testing.
   The model never sees the test stream while learning, so the accuracy
   printed at the end is measured on data it has not memorised.
3. Turns both streams into feature windows (see features.py) and
   normalizes them using statistics from the training data only.
4. Trains a random forest of 100 decision trees (scikit-learn
   RandomForestClassifier).
5. Prints overall accuracy, a per-letter breakdown and a confusion table.
6. Saves the model to data/models/ so the classifier can load it later.

Important: all data here is synthetic. A high score shows the pipeline is
wired correctly. It does not show the model would recognise real signing.
No real glove data exists yet.

Run from the repository root:

    .venv/bin/python -m signtalk.model.train
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from signtalk.features import (
    DEFAULT_WINDOW_SIZE,
    DEFAULT_WINDOW_STEP,
    Normalizer,
    build_dataset,
    feature_names,
)
from signtalk.sensors.synthetic import CHANNEL_NAMES, SyntheticSource

DEFAULT_MODEL_PATH = Path("data/models/gesture_model.joblib")


def record(seconds: float, seed: int) -> tuple[list[tuple[float, ...]], list[str]]:
    """Collect `seconds` of labelled synthetic frames as plain vectors and labels."""
    source = SyntheticSource(seed=seed)
    count = int(seconds * source.sample_rate_hz)
    vectors, labels = [], []
    for frame, label in itertools.islice(source.labelled_frames(), count):
        vectors.append(frame.vector)
        labels.append(label)
    return vectors, labels


def train(
    train_seconds: float = 300.0,
    test_seconds: float = 60.0,
    window_size: int = DEFAULT_WINDOW_SIZE,
    window_step: int = DEFAULT_WINDOW_STEP,
    seed: int = 0,
) -> dict:
    """Train and evaluate. Returns everything needed to save and reuse the model."""
    train_vecs, train_labels = record(train_seconds, seed=seed)
    test_vecs, test_labels = record(test_seconds, seed=seed + 1000)

    X_train, y_train = build_dataset(train_vecs, train_labels, window_size, window_step)
    X_test, y_test = build_dataset(test_vecs, test_labels, window_size, window_step)

    normalizer = Normalizer().fit(X_train)
    model = RandomForestClassifier(n_estimators=100, random_state=seed)
    model.fit(normalizer.transform(X_train), y_train)

    predicted = model.predict(normalizer.transform(X_test))
    return {
        "model": model,
        "normalizer": normalizer,
        "window_size": window_size,
        "window_step": window_step,
        "channel_names": list(CHANNEL_NAMES),
        "feature_names": feature_names(CHANNEL_NAMES),
        "classes": [str(c) for c in model.classes_],
        "data_source": "synthetic",
        "n_train_windows": len(y_train),
        "n_test_windows": len(y_test),
        "y_test": y_test,
        "predicted": predicted,
    }


def print_report(result: dict) -> None:
    y_test, predicted, classes = result["y_test"], result["predicted"], result["classes"]
    print(f"Training windows: {result['n_train_windows']}   Test windows: {result['n_test_windows']}")
    print(f"Window: {result['window_size']} frames, step {result['window_step']}, "
          f"{len(result['feature_names'])} features")
    print("Data source: synthetic (not real sensor data)\n")
    print(f"Test accuracy: {accuracy_score(y_test, predicted):.3f}\n")
    print(classification_report(y_test, predicted, labels=classes, digits=3, zero_division=0))

    matrix = confusion_matrix(y_test, predicted, labels=classes)
    width = max(len(c) for c in classes) + 1
    print("Confusion table (rows = true label, columns = predicted):")
    print(" " * width + "".join(f"{c[:5]:>7}" for c in classes))
    for name, row in zip(classes, matrix):
        print(f"{name:<{width}}" + "".join(f"{n:>7}" for n in row))


def save(result: dict, path: Path) -> None:
    """Save the model with what it needs at prediction time. Test results are not saved."""
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = {k: v for k, v in result.items() if k not in ("y_test", "predicted")}
    joblib.dump(keep, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the gesture classifier on synthetic data.")
    parser.add_argument("--train-seconds", type=float, default=300.0)
    parser.add_argument("--test-seconds", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    result = train(args.train_seconds, args.test_seconds, seed=args.seed)
    print_report(result)
    save(result, args.out)
    print(f"\nSaved model to {args.out}")


if __name__ == "__main__":
    main()

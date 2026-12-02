"""Train the gesture classifier on camera recordings and report the results.

The webcam is a stand-in for the glove, not the product. This model learns
from real hands seen by the camera. It is not a glove model.

Data: every session recorded by scripts/collect.py under data/camera/,
one folder per label (A, B, C, L, Y and TRANSITION).

How the data is split (by time, not at random):
    Each session is cut in time. The first 70 percent trains the model and
    the last 30 percent tests it. A gap of one window (10 frames) is
    dropped at the cut, so no test window starts right where a training
    window ends. Frames are never shuffled between the two parts.

How classes are balanced (equal counts):
    Frames are grouped into windows of 10 consecutive frames, 5 frames
    apart, inside each part of each session. Each class then gets the same
    number of windows, capped at the smallest class's count. For a label
    with several sessions (C has three), windows are drawn from every
    session in proportion to its size, spread evenly through each session.
    Balancing uses windows rather than single frames because a window needs
    10 consecutive frames; picking scattered frames would break them up.
    The test part is balanced the same way, separately.

How to read the accuracy:
    The printed accuracy is a SAME-SESSION TIME SPLIT. It is optimistic.
    Training and test frames come from the same recording: the same person,
    lighting, distance and way of holding each letter, seconds apart. It
    does not show how the model does on a new session, another day or
    another person. The confusion table shows which letters get mixed up.

Run from the repository root:

    .venv/bin/python -m signtalk.model.train_camera
    .venv/bin/python -m signtalk.model.train_camera --exclude C_20261202-150906.csv

The model is saved to data/models/camera_gesture_model.joblib. The synthetic
model used by scripts/demo.py is not touched.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from signtalk.features import (
    DEFAULT_WINDOW_SIZE,
    DEFAULT_WINDOW_STEP,
    Normalizer,
    feature_names,
    sliding_windows,
    window_features,
)
from signtalk.sensors.synthetic import CHANNEL_NAMES

DATA_DIR = Path("data/camera")
DEFAULT_MODEL_PATH = Path("data/models/camera_gesture_model.joblib")
TRAIN_FRACTION = 0.7
SPLIT_NAME = "same-session time split"
SPLIT_WARNING = (
    "This is a same-session time split. It is optimistic: training and test frames "
    "come from the same recording (same person, lighting and hand position, seconds "
    "apart). It does not measure accuracy on a new session or a new person."
)


def load_sessions(data_dir: Path, exclude: set[str]) -> list[dict]:
    """Read every session CSV under data_dir, in time order within each file."""
    sessions = []
    for path in sorted(data_dir.glob("*/*.csv")):
        if path.name in exclude:
            continue
        with path.open() as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        vectors = [[float(r[ch]) for ch in CHANNEL_NAMES] for r in rows]
        sessions.append({"name": path.name, "label": rows[0]["label"], "vectors": vectors})
    if not sessions:
        raise FileNotFoundError(f"No session files found in {data_dir}. Record some with scripts/collect.py.")
    return sessions


def session_windows(vectors: list, size: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Split one session by time and return (train windows, test windows) as feature rows."""
    cut = int(len(vectors) * TRAIN_FRACTION)
    train_part = vectors[:cut]
    test_part = vectors[cut + size :]  # gap of one window at the cut

    def rows(part):
        feats = [window_features(w) for w in sliding_windows(part, size, step)]
        return np.vstack(feats) if feats else np.empty((0, len(CHANNEL_NAMES) * 4))

    return rows(train_part), rows(test_part)


def proportional_quotas(sizes: list[int], total: int) -> list[int]:
    """Split `total` across groups in proportion to their sizes, summing exactly to total."""
    available = sum(sizes)
    raw = [total * s / available for s in sizes]
    quotas = [int(r) for r in raw]
    leftovers = sorted(range(len(sizes)), key=lambda i: raw[i] - quotas[i], reverse=True)
    for i in leftovers[: total - sum(quotas)]:
        quotas[i] += 1
    return [min(q, s) for q, s in zip(quotas, sizes)]


def evenly_spaced(rows: np.ndarray, count: int) -> np.ndarray:
    """Pick `count` rows spread evenly through the session, keeping time order."""
    if count >= len(rows):
        return rows
    idx = np.linspace(0, len(rows) - 1, count).round().astype(int)
    return rows[idx]


def balance(per_label: dict[str, list[np.ndarray]]) -> tuple[np.ndarray, np.ndarray, int]:
    """Equal windows per label, capped at the smallest label; multi-session labels drawn proportionally."""
    cap = min(sum(len(r) for r in parts) for parts in per_label.values())
    X, y = [], []
    for label, parts in sorted(per_label.items()):
        quotas = proportional_quotas([len(p) for p in parts], cap)
        for part, q in zip(parts, quotas):
            picked = evenly_spaced(part, q)
            X.append(picked)
            y += [label] * len(picked)
    return np.vstack(X), np.asarray(y), cap


def train(
    data_dir: Path = DATA_DIR,
    exclude: set[str] | None = None,
    window_size: int = DEFAULT_WINDOW_SIZE,
    window_step: int = DEFAULT_WINDOW_STEP,
    seed: int = 0,
) -> dict:
    sessions = load_sessions(data_dir, exclude or set())

    train_parts, test_parts = defaultdict(list), defaultdict(list)
    counts = defaultdict(lambda: {"sessions": 0, "frames": 0, "train_available": 0, "test_available": 0})
    for s in sessions:
        tr, te = session_windows(s["vectors"], window_size, window_step)
        train_parts[s["label"]].append(tr)
        test_parts[s["label"]].append(te)
        c = counts[s["label"]]
        c["sessions"] += 1
        c["frames"] += len(s["vectors"])
        c["train_available"] += len(tr)
        c["test_available"] += len(te)

    empty = [l for l, c in counts.items() if c["train_available"] == 0 or c["test_available"] == 0]
    if empty:
        raise ValueError(f"Labels {empty} have too few frames to make both training and test windows.")

    X_train, y_train, train_cap = balance(train_parts)
    X_test, y_test, test_cap = balance(test_parts)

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
        "data_source": "camera",
        "evaluation": SPLIT_NAME,
        "accuracy": float(accuracy_score(y_test, predicted)),
        "sessions": [s["name"] for s in sessions],
        "counts": {k: dict(v) for k, v in counts.items()},
        "train_cap": train_cap,
        "test_cap": test_cap,
        "y_test": y_test,
        "predicted": predicted,
    }


def print_report(r: dict) -> None:
    print("Camera data. The webcam is a stand-in for the glove, not glove data.")
    print(f"Sessions used: {len(r['sessions'])}. Window {r['window_size']} frames, step "
          f"{r['window_step']}. Split: first {TRAIN_FRACTION:.0%} of each session trains, "
          f"last {1 - TRAIN_FRACTION:.0%} tests.\n")

    print("Per-class counts (windows: available -> used after balancing)")
    print(f"{'label':<11}{'sessions':>9}{'frames':>8}{'train':>16}{'test':>14}")
    for label in r["classes"]:
        c = r["counts"][label]
        print(f"{label:<11}{c['sessions']:>9}{c['frames']:>8}"
              f"{c['train_available']:>9} -> {r['train_cap']:<4}{c['test_available']:>7} -> {r['test_cap']:<4}")
    if "TRANSITION" not in r["classes"]:
        print("No TRANSITION sessions found. The model can only answer with a letter.")

    y_test, predicted, classes = r["y_test"], r["predicted"], r["classes"]
    print(f"\nAccuracy ({SPLIT_NAME}): {r['accuracy']:.3f} on {len(y_test)} test windows")
    print(SPLIT_WARNING + "\n")
    print(classification_report(y_test, predicted, labels=classes, digits=3, zero_division=0))

    matrix = confusion_matrix(y_test, predicted, labels=classes)
    width = max(len(c) for c in classes) + 1
    print("Confusion table (rows = true label, columns = predicted):")
    print(" " * width + "".join(f"{c[:5]:>7}" for c in classes))
    for name, row in zip(classes, matrix):
        print(f"{name:<{width}}" + "".join(f"{n:>7}" for n in row))


def save(r: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({k: v for k, v in r.items() if k not in ("y_test", "predicted")}, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the classifier on camera recordings.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--exclude", nargs="*", default=[], help="session CSV file names to leave out")
    args = parser.parse_args()

    result = train(args.data_dir, set(args.exclude))
    print_report(result)
    save(result, args.out)
    print(f"\nSaved model to {args.out}")


if __name__ == "__main__":
    main()

"""Test the camera-trained model on a public hand landmark dataset, without retraining.

This is a CROSS-SUBJECT TEST ON PUBLIC DATA. The dataset was recorded by
other people, on other cameras, at another time. Nothing from it was used
to train the model. The model file is only read, never changed.

Dataset:
    "ASL Alphabet Hand Landmarks" by borisgraudt on Kaggle
    (kaggle.com/datasets/borisgraudt/asl-alphabet-hand-landmarks), version 1.
    Licence: CC0 1.0 (public domain). 10,508 samples across 26 letters.
    Only A, B, C, L and Y are used here (2,015 samples).
    Each sample is one MediaPipe hand: 21 points, x and y in image
    coordinates (0 to 1), z relative depth, stored as 63 numbers.

How each sample is tested:
    1. The 63 numbers are reshaped to 21 points of (x, y, z).
    2. Our own converter, signtalk.sensors.camera.landmarks_to_vector, turns
       them into the same 12 glove-shaped channels used in training. Every
       hand is treated as a right hand, because the dataset does not record
       handedness.
    3. The dataset has single frames, and the model reads windows of 10
       frames. Each frame is repeated 10 times to fill a window.
    4. The model predicts one label for that window.

Known differences from our training data, which all count against the model:
    - Repeated frames have no frame-to-frame change, so the gyroscope
      channels are 0 and every channel's spread in the window is 0. The
      training windows always had some movement and jitter.
    - The points are in image coordinates, not the 3-D meters MediaPipe
      gives from a live camera. Bend angles do not depend on position or
      scale, but x and y are scaled by image width and height separately.
      Measured effect: their straight fingers read about 0.05 flex, ours
      0.2 to 0.3.
    - The dataset README says the points are centred on the wrist. The
      files are not: the wrist sits near (0.76, 0.71). This does not affect
      angles.
    - The model can also answer TRANSITION. That counts as wrong here.

Run from the repository root (the dataset must be unzipped first; see
data/README.md):

    .venv/bin/python scripts/eval_public_landmarks.py

Writes docs/results/public_landmarks_eval.md and .json.

To test the model trained on 2-D image points instead
(`python -m signtalk.model.train_camera --coords image`), which matches the
public dataset's format:

    .venv/bin/python scripts/eval_public_landmarks.py --model data/models/camera_2d_gesture_model.joblib

Writes docs/results/public_landmarks_eval_2d.md and .json. Its control uses
our own held-out frames rebuilt from 2-D image points, the same format.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.metrics import accuracy_score, confusion_matrix  # noqa: E402

from signtalk.model.classify import Classifier  # noqa: E402
from signtalk.sensors.camera import landmarks_to_vector  # noqa: E402

DATASET_DIR = Path("data/external/asl_alphabet_hand_landmarks")
MODEL_PATH = Path("data/models/camera_gesture_model.joblib")
RESULTS_DIR = Path("docs/results")
LETTERS = ("A", "B", "C", "L", "Y")
TEST_NAME = "cross-subject test on public data"
TEST_STATEMENT = (
    "This is a cross-subject test on public data recorded by other people on other "
    "cameras. The model was trained only on one person's webcam recordings and never "
    "saw this dataset. Each public sample is a single frame, repeated 10 times to fill "
    "the model's 10-frame window."
)


def load_samples(dataset_dir: Path) -> list[tuple[str, str, np.ndarray]]:
    samples = []
    for letter in LETTERS:
        files = sorted((dataset_dir / "landmarks" / letter).glob("*.npy"))
        if not files:
            raise FileNotFoundError(f"No samples for {letter} in {dataset_dir}/landmarks/{letter}")
        for f in files:
            points = np.load(f, allow_pickle=False).astype(float).reshape(21, 3)
            samples.append((letter, f.name, points))
    return samples


def control_own_frames_2d(clf: Classifier, landmark_dir: Path) -> dict | None:
    """The same control for the 2-D model: our held-out frames, rebuilt from 2-D image points."""
    from signtalk.model.train_camera import TRAIN_FRACTION, load_sessions

    total = correct = 0
    for s in load_sessions(landmark_dir, set(), coords="image"):
        if s["label"] not in LETTERS:
            continue
        for vector in s["vectors"][int(len(s["vectors"]) * TRAIN_FRACTION):]:
            total += 1
            correct += clf.predict([vector] * clf.window_size)[0] == s["label"]
    if total == 0:
        return None
    return {"frames": total, "correct": correct, "accuracy": round(correct / total, 4)}


def control_own_frames(clf: Classifier, camera_dir: Path) -> dict | None:
    """Same single-frame repetition applied to our own held-out frames.

    Uses the last 30 percent of each of our letter sessions, the same part
    train_camera.py holds out for testing. If these still score well, the
    repetition is not what makes the public data fail.
    """
    import csv

    from signtalk.sensors.synthetic import CHANNEL_NAMES

    total = correct = 0
    for letter in LETTERS:
        for path in sorted((camera_dir / letter).glob("*.csv")):
            with path.open() as f:
                rows = list(csv.DictReader(f))
            for row in rows[int(len(rows) * 0.7):]:
                vector = [float(row[ch]) for ch in CHANNEL_NAMES]
                total += 1
                correct += clf.predict([vector] * clf.window_size)[0] == letter
    if total == 0:
        return None
    return {"frames": total, "correct": correct, "accuracy": round(correct / total, 4)}


def coordinate_comparison_summary(path: Path = Path("docs/results/coordinate_comparison.txt")) -> str | None:
    """The summary line from scripts/compare_coordinates.py, if that test has been run."""
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        if line.startswith("Across letters"):
            return line.strip()
    return None


def file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(dataset_dir: Path, model_path: Path) -> dict:
    clf = Classifier.load(model_path)
    if clf.data_source not in ("camera", "camera_image"):
        raise ValueError(f"Expected a camera-trained model, got one trained on {clf.data_source}")
    two_d = clf.data_source == "camera_image"

    y_true, y_pred, confidences = [], [], []
    for letter, _name, points in load_samples(dataset_dir):
        vector, _rotation = landmarks_to_vector(points, is_left=False, previous_rotation=None, dt=0.0)
        window = [vector] * clf.window_size  # single frame repeated to fill the window
        label, confidence = clf.predict(window)
        y_true.append(letter)
        y_pred.append(label)
        confidences.append(confidence)

    columns = list(LETTERS) + sorted(set(y_pred) - set(LETTERS))
    matrix = confusion_matrix(y_true, y_pred, labels=columns)
    per_letter = {}
    for i, letter in enumerate(LETTERS):
        total = int(matrix[i].sum())
        per_letter[letter] = {"samples": total, "correct": int(matrix[i, i]),
                              "recall": round(matrix[i, i] / total, 4) if total else 0.0}

    return {
        "test": TEST_NAME,
        "statement": TEST_STATEMENT,
        "date": date.today().isoformat(),
        "dataset": "borisgraudt/asl-alphabet-hand-landmarks (Kaggle, version 1, CC0 1.0)",
        "dataset_zip_sha256": file_sha256(dataset_dir / "dataset.zip"),
        "model": str(model_path),
        "model_sha256": file_sha256(model_path),
        "model_trained_on": clf.data_source,
        "model_coords": "2-D image points" if two_d else "3-D world points",
        "window": f"{clf.window_size} copies of one frame",
        "letters": list(LETTERS),
        "samples": len(y_true),
        "correct": int(sum(t == p for t, p in zip(y_true, y_pred))),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "chance_level": round(1 / len(LETTERS), 4),
        "mean_confidence": round(float(np.mean(confidences)), 4),
        "per_letter": per_letter,
        "confusion_columns": columns,
        "confusion_matrix": matrix.tolist(),
        "control_own_frames_repeated": (control_own_frames_2d(clf, Path("data/camera_landmarks")) if two_d
                                        else control_own_frames(clf, Path("data/camera"))),
    }


def format_report(r: dict) -> str:
    cols = r["confusion_columns"]
    two_d = r["model_trained_on"] == "camera_image"
    lines = [
        "# Cross-subject test on public hand landmark data"
        + (", model trained on 2-D image points" if two_d else ""),
        "",
        f"**{r['statement']}**",
        "",
    ]
    if two_d:
        lines += [
            "This model was trained on our webcam recordings with the 12 channels computed from "
            "2-D image points, the same format as the public files. The earlier model, trained on "
            "3-D world points, scored 0.199 on the same samples (`docs/results/public_landmarks_eval.md`).",
            "",
        ]
    lines += [
        f"- Dataset: {r['dataset']}",
        f"- Letters: {', '.join(r['letters'])}. Samples: {r['samples']}.",
        f"- Model: `{r['model']}`, trained on {r['model_trained_on']} recordings, not changed.",
        f"- Window: {r['window']}.",
        f"- Date run: {r['date']}. Script: `scripts/eval_public_landmarks.py`.",
        "",
        f"**Accuracy: {r['accuracy']:.3f}** ({r['correct']} of {r['samples']} samples). "
        f"Chance level for 5 letters is {r['chance_level']:.2f}. "
        f"Mean model confidence: {r['mean_confidence']:.2f}.",
        "",
        "| Letter | Samples | Correct | Recall |",
        "|---|---|---|---|",
    ]
    for letter, v in r["per_letter"].items():
        lines.append(f"| {letter} | {v['samples']} | {v['correct']} | {v['recall']:.3f} |")
    lines += [
        "",
        "Confusion table (rows are the true letter, columns are the model's answer):",
        "",
        "| true \\ predicted | " + " | ".join(cols) + " |",
        "|---" * (len(cols) + 1) + "|",
    ]
    for letter, row in zip(r["letters"], r["confusion_matrix"]):
        lines.append(f"| {letter} | " + " | ".join(str(n) for n in row) + " |")
    control = r["control_own_frames_repeated"]
    if control:
        lines += [
            "",
            f"Control: the same single-frame repetition on our own held-out frames (last 30 "
            f"percent of each session) scored {control['accuracy']:.3f} ({control['correct']} of "
            f"{control['frames']})."
            + ("" if two_d else " The repetition is therefore not what makes the public data "
               "fail. The public hands produce channel values outside the ranges the model learned "
               "from one person on one webcam."),
        ]
    comparison = None if two_d else coordinate_comparison_summary()
    if comparison:
        lines += [
            "",
            "Cause: a later test, `scripts/compare_coordinates.py`, read our own hand in both "
            "coordinate systems on the same frames. " + comparison + " The 0.199 result "
            "therefore mainly reflects the format mismatch: the model was trained on 3-D points "
            "in meters, and the public files store 2-D image points. Whether the model works on "
            "other people once both sides use the same format has not been tested. Details: "
            "`docs/results/coordinate_comparison.txt`.",
        ]
    lines += [
        "",
        "Differences between this data and the training data (see the script docstring):",
        "single frames repeated, so gyroscope and within-window spread are 0;",
        ("handedness unknown, all treated as right hands." if two_d else
         "image coordinates rather than 3-D meters; handedness unknown, all treated as right hands."),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-subject test on public landmark data.")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    result = evaluate(args.dataset_dir, args.model)
    report = format_report(result)
    print(report)

    stem = "public_landmarks_eval_2d" if result["model_trained_on"] == "camera_image" else "public_landmarks_eval"
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.results_dir / f"{stem}.md").write_text(report)
    print(f"Wrote {args.results_dir}/{stem}.md and .json")


if __name__ == "__main__":
    main()

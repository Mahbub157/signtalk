"""Separate the two possible causes of the 0.199 cross-subject result.

Background: on the public Kaggle dataset, the camera model scored 0.199,
chance level for 5 letters (docs/results/public_landmarks_eval.md). The
public hands convert to the right shapes (A a fist, B an open hand), but our
own finger bend values read 0.15 to 0.25 higher than theirs, for both A and
B. Two explanations fit:

    1. Coordinate system. Our live pipeline computes the 12 channels from
       MediaPipe's 3-D "world" points in meters. The public files store 2-D
       "image" points (x and y as a share of the image width and height).
       The same hand may give different bend angles in the two systems.
    2. Different people and poses. Their hands and camera angle differ
       from ours.

This script tells them apart. It reads sessions recorded with
`scripts/collect.py <letter> --save-landmarks`, which keep both point sets
for the same frames, and runs our own converter on each:

    - our hand, 3-D world points (what the model was trained on)
    - our hand, 2-D image points (the public dataset's format)
    - the public hands, 2-D image points

If our hand in 2-D image points lands close to the public values, the
coordinate system explains the offset. If it stays close to our 3-D values,
the offset comes from the people and poses.

The webcam is a stand-in for the glove. Nothing here involves glove data.

Run from the repository root, after recording at least A and B with
--save-landmarks:

    .venv/bin/python scripts/compare_coordinates.py

Writes docs/results/coordinate_comparison.txt.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signtalk.sensors.camera import landmarks_to_vector  # noqa: E402

LANDMARK_DIR = Path("data/camera_landmarks")
PUBLIC_DIR = Path("data/external/asl_alphabet_hand_landmarks/landmarks")
RESULT_PATH = Path("docs/results/coordinate_comparison.txt")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# Our hand in 2-D counts as "close to the public values" if the average
# finger difference is under this much.
CLOSE = 0.05


def flex_of(points: np.ndarray, is_left: bool) -> np.ndarray:
    vector, _ = landmarks_to_vector(points, is_left, None, 0.0)
    return np.asarray(vector[:5])


def load_ours(letter: str, landmark_dir: Path) -> dict | None:
    files = sorted((landmark_dir / letter).glob("*.landmarks.npz"))
    if not files:
        return None
    world, image, left, csv_flex = [], [], [], []
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            world.append(z["world"])
            image.append(z["image"])
            left.append(z["is_left"])
        with f.with_name(f.name.replace(".landmarks.npz", ".csv")).open() as c:
            csv_flex += [[float(r[f"flex_{n}"]) for n in FINGERS] for r in csv.DictReader(c)]
    world, image, left = np.concatenate(world), np.concatenate(image), np.concatenate(left)
    return {
        "sessions": len(files),
        "frames": len(world),
        "left_share": float(left.mean()) if len(left) else 0.0,
        "world": np.array([flex_of(p, l) for p, l in zip(world, left)]),
        "image": np.array([flex_of(p, l) for p, l in zip(image, left)]),
        "csv": np.asarray(csv_flex),
    }


def load_public(letter: str, public_dir: Path) -> np.ndarray | None:
    files = sorted((public_dir / letter).glob("*.npy"))
    if not files:
        return None
    pts = [np.load(f, allow_pickle=False).astype(float).reshape(21, 3) for f in files]
    return np.array([flex_of(p, False) for p in pts])


def main() -> None:
    parser = argparse.ArgumentParser(description="3-D world vs 2-D image points on the same frames.")
    parser.add_argument("--landmark-dir", type=Path, default=LANDMARK_DIR)
    parser.add_argument("--public-dir", type=Path, default=PUBLIC_DIR)
    parser.add_argument("--out", type=Path, default=RESULT_PATH)
    args = parser.parse_args()

    out: list[str] = []
    say = out.append
    say("Coordinate system comparison: our hand in 3-D world points vs 2-D image points,")
    say("against the public dataset (2-D image points). Webcam stand-in, not glove data.")
    say("Values are mean finger bend, 0 straight to 1 bent, from signtalk/sensors/camera.py.\n")

    closed_shares = []
    for letter in sorted(p.name for p in args.landmark_dir.iterdir() if p.is_dir()) if args.landmark_dir.exists() else []:
        ours, public = load_ours(letter, args.landmark_dir), load_public(letter, args.public_dir)
        if ours is None or public is None:
            continue
        # Check: 3-D points through the converter must reproduce the saved CSV values.
        reproduce = float(np.abs(ours["world"] - ours["csv"]).max()) if len(ours["csv"]) == len(ours["world"]) else float("nan")
        w, i, p = ours["world"].mean(0), ours["image"].mean(0), public.mean(0)
        gap_world = float(np.abs(w[1:] - p[1:]).mean())  # four fingers; the thumb is measured poorly
        gap_image = float(np.abs(i[1:] - p[1:]).mean())
        closed = 1 - gap_image / gap_world if gap_world > 0 else float("nan")
        closed_shares.append((gap_world, gap_image))

        say(f"Letter {letter}: {ours['frames']} of our frames from {ours['sessions']} session(s), "
            f"{len(public)} public samples. Our hand reported as left in {ours['left_share']:.0%} of frames.")
        say(f"  {'':28}" + "".join(f"{n:>8}" for n in FINGERS))
        say(f"  {'ours, 3-D world points':28}" + "".join(f"{v:8.2f}" for v in w))
        say(f"  {'ours, 2-D image points':28}" + "".join(f"{v:8.2f}" for v in i))
        say(f"  {'public, 2-D image points':28}" + "".join(f"{v:8.2f}" for v in p))
        say(f"  Average gap to public, index to pinky: 3-D {gap_world:.2f}, 2-D {gap_image:.2f}. "
            f"Switching to 2-D closes {closed:.0%} of the gap.")
        say(f"  Check: 3-D values match the saved CSV to within {reproduce:.5f}.\n")

    if not closed_shares:
        say("No sessions found. Record some with: .venv/bin/python scripts/collect.py A --save-landmarks")
    else:
        total_world = sum(g for g, _ in closed_shares)
        total_image = sum(g for _, g in closed_shares)
        mean_closed = 1 - total_image / total_world if total_world > 0 else float("nan")
        say(f"Across letters (gaps added together), switching our hand to 2-D image points "
            f"closes {mean_closed:.0%} of the gap: {total_world:.2f} in 3-D, {total_image:.2f} in 2-D.")
        if total_world < 0.05 * len(closed_shares):
            say("The 3-D gap itself is under 0.05 per letter, so there is little offset to "
                "explain and no finding is drawn.")
        elif mean_closed >= 0.75:
            say("Finding: the coordinate system explains most of the offset. The 0.199 result is "
                "mainly a format difference, not only a failure to generalise across people.")
        elif mean_closed <= 0.25:
            say("Finding: the coordinate system explains little of the offset. The 0.199 result is "
                "mainly a difference in people, poses or cameras.")
        else:
            say("Finding: both causes contribute. The coordinate system explains part of the "
                "offset; the rest comes from people, poses or cameras.")
        say("Limit: one person's hand, one short session per letter.")

    text = "\n".join(out) + "\n"
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

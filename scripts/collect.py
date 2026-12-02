"""Record a labelled session of one gesture from the camera, for training.

The webcam is a stand-in for the glove, not the product. Recordings made
here train the classifier on real human hands. They are not glove data.

How a session works:
    1. You choose a gesture label, for example A.
    2. The camera opens and counts down 3 seconds. Images during the
       countdown are thrown away, which also gives the camera time to
       adjust its exposure.
    3. It records for a set time (10 seconds by default). Hold the gesture,
       and move your hand a little (tilt, shift, nearer and farther) so the
       recording covers natural variation.
    4. It writes the frames to data/camera/<label>/ and reports how many
       camera images it saw and what share had a hand detected.

Only images with a hand detected become frames. The share with a hand is
reported so a poor session can be spotted and recorded again.

Why these five gestures:
    The glove's main signal is five flex sensors, one per finger. A gesture
    set is only useful if the five bend values tell the gestures apart. These
    five were chosen for that, not in alphabetical order:

        A  fist, thumb alongside      thumb straight, four fingers bent
        B  flat hand, fingers up      four fingers straight, thumb folded
        C  all fingers curved         every finger half bent
        L  index and thumb extended   thumb and index straight, three bent
        Y  thumb and pinky extended   thumb and pinky straight, three bent

    Every pair differs by a full bend on at least one finger, except C,
    which sits halfway on every finger and so differs from each of the
    others by about half a bend on most fingers. All five are held still,
    so no motion is needed to recognise them (unlike J and Z). Letters such
    as M, N, S and T were left out because they differ mainly in where the
    thumb sits inside a fist, which flex sensors cannot see.

    Camera recordings on 2 December 2026 showed C closer to B than planned:
    a flat hand reads about 0.2 to 0.3 per finger and a C about 0.4 to 0.5,
    not 0.5 apart. See data/camera/C for three C sessions.

The sixth label, TRANSITION:
    The moments between letters. Without examples of these, the model must
    call every in-between hand shape one of the five letters. To record it,
    move steadily from letter to letter (A to B to C to L to Y and around
    again, in varied orders) without pausing on any letter. Pausing would
    put letter shapes under the TRANSITION label.

Run from the repository root, in Terminal (which needs camera permission):

    .venv/bin/python scripts/collect.py A
    .venv/bin/python scripts/collect.py B --seconds 15
    .venv/bin/python scripts/collect.py TRANSITION --seconds 60
    .venv/bin/python scripts/collect.py Y --no-show
    .venv/bin/python scripts/collect.py A --save-landmarks

--save-landmarks also keeps the raw hand points for every frame, in two
coordinate systems (3-D meters and 2-D image), and writes the session to
data/camera_landmarks/ instead of data/camera/, so it is not used for
training. scripts/compare_coordinates.py reads these sessions.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signtalk.sensors.camera import CameraSource  # noqa: E402
from signtalk.sensors.synthetic import CHANNEL_NAMES  # noqa: E402

GESTURES = {
    "A": "fist, thumb alongside",
    "B": "flat hand, four fingers extended",
    "C": "all fingers curved",
    "L": "index and thumb extended",
    "Y": "thumb and pinky extended",
    "TRANSITION": "moving between letters without pausing on any",
}
COUNTDOWN_SECONDS = 3
DEFAULT_SECONDS = 10.0
DATA_DIR = Path("data/camera")
# Sessions recorded with --save-landmarks go here, apart from the training
# data, so train_camera.py does not pick them up.
LANDMARK_DIR = Path("data/camera_landmarks")


class _SessionDone(Exception):
    pass


def record_session(
    label: str,
    seconds: float = DEFAULT_SECONDS,
    show: bool = True,
    min_confidence: float = 0.5,
    out_dir: Path = DATA_DIR,
    source_factory=CameraSource,
    save_landmarks: bool = False,
) -> dict:
    """Run one countdown and recording. Returns the session summary that is saved.

    With save_landmarks, also writes <stem>.landmarks.npz holding the raw 3-D
    world points and 2-D image points behind every saved frame.
    """
    state = {"start": None, "said": None, "images": 0}
    rows: list[list] = []
    world_points, image_points, left_flags = [], [], []

    def phase_at(elapsed: float) -> str:
        if elapsed < COUNTDOWN_SECONDS:
            return "countdown"
        return "recording" if elapsed < COUNTDOWN_SECONDS + seconds else "done"

    def on_image(image, hand_points):
        if state["start"] is None:
            state["start"] = time.monotonic()
        elapsed = time.monotonic() - state["start"]
        phase = phase_at(elapsed)
        if phase == "done":
            raise _SessionDone
        if phase == "countdown":
            remaining = COUNTDOWN_SECONDS - int(elapsed)
            if state["said"] != remaining:
                state["said"] = remaining
                print(f"  {remaining}...", flush=True)
            banner = f"Get ready: {label}  {remaining}"
        else:
            if state["said"] != "rec":
                state["said"] = "rec"
                hint = ("Keep moving between letters, do not pause." if label == "TRANSITION"
                        else "Hold the gesture, move a little.")
                print(f"  Recording {label} for {seconds:g} s. {hint}", flush=True)
            state["images"] += 1
            banner = f"RECORDING {label}  {COUNTDOWN_SECONDS + seconds - elapsed:.0f} s"
        if show:
            import cv2

            h, w = image.shape[:2]
            for p in hand_points or []:
                cv2.circle(image, (int(p.x * w), int(p.y * h)), 4, (0, 255, 0), -1)
            cv2.putText(image, banner, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            cv2.putText(image, "CAMERA STAND-IN, NOT THE GLOVE", (10, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow("SignTalk collect", image)
            cv2.waitKey(1)

    source = source_factory(on_image=on_image, min_confidence=min_confidence)
    frames = source.frames()
    try:
        for frame in frames:
            # Frames are yielded after on_image ran for the same image, so the
            # phase is already up to date.
            if state["said"] == "rec":
                rows.append([f"{frame.timestamp:.4f}", label, *(f"{v:.5f}" for v in frame.vector)])
                if save_landmarks:
                    lm = source.last_landmarks
                    world_points.append(lm["world"])
                    image_points.append(lm["image"])
                    left_flags.append(lm["is_left"])
    except _SessionDone:
        pass
    finally:
        frames.close()

    created = datetime.now()
    session_dir = out_dir / label
    session_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{label}_{created:%Y%m%d-%H%M%S}"
    csv_path = session_dir / f"{stem}.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "label", *CHANNEL_NAMES])
        writer.writerows(rows)

    summary = {
        "label": label,
        "gesture": GESTURES.get(label, ""),
        "source": "camera",
        "note": "Webcam stand-in for the glove. Not glove data.",
        "created": created.isoformat(timespec="seconds"),
        "seconds": seconds,
        "camera_images": state["images"],
        "frames_with_hand": len(rows),
        "hand_fraction": round(len(rows) / state["images"], 4) if state["images"] else 0.0,
        "images_per_second": round(state["images"] / seconds, 2),
        "min_confidence": min_confidence,
        "csv": csv_path.name,
    }
    if save_landmarks:
        import numpy as np

        npz_path = session_dir / f"{stem}.landmarks.npz"
        np.savez(
            npz_path,
            world=np.asarray(world_points, dtype=float).reshape(-1, 21, 3),
            image=np.asarray(image_points, dtype=float).reshape(-1, 21, 3),
            is_left=np.asarray(left_flags, dtype=bool),
        )
        summary["landmarks"] = npz_path.name
    (session_dir / f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    summary["csv_path"] = str(csv_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Record one labelled gesture session from the camera.")
    parser.add_argument("label", type=str.upper, choices=sorted(GESTURES), help="gesture to record")
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS, help="recording length")
    parser.add_argument("--min-confidence", type=float, default=0.5,
                        help="MediaPipe hand confidence setting, 0 to 1 (default 0.5)")
    parser.add_argument("--no-show", action="store_true", help="no preview window")
    parser.add_argument("--save-landmarks", action="store_true",
                        help=f"also save raw 3-D and 2-D hand points, to {LANDMARK_DIR} "
                             "(kept apart from training data)")
    args = parser.parse_args()

    print("SignTalk data collection. The webcam is a stand-in for the glove.")
    print(f"Gesture {args.label}: {GESTURES[args.label]}")
    out_dir = LANDMARK_DIR if args.save_landmarks else DATA_DIR
    s = record_session(args.label, args.seconds, not args.no_show, args.min_confidence,
                       out_dir=out_dir, save_landmarks=args.save_landmarks)

    print(f"\nSaved {s['frames_with_hand']} frames to {s['csv_path']}")
    if args.save_landmarks:
        print(f"Saved raw hand points to {Path(s['csv_path']).parent / s['landmarks']}")
    print(f"Camera images during recording: {s['camera_images']} "
          f"({s['images_per_second']:.0f} per second)")
    print(f"Images with a hand detected: {s['frames_with_hand']} of {s['camera_images']} "
          f"({100 * s['hand_fraction']:.0f}%)")
    if s["hand_fraction"] < 0.8:
        print("Under 80% of images had a hand. Consider recording this gesture again "
              "(run scripts/camera_diagnostic.py for causes).")


if __name__ == "__main__":
    main()

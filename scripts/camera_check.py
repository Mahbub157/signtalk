"""Read the webcam for a few seconds and print glove-shaped frames from your hand.

The webcam is a stand-in for the glove, not the product. This script only
checks that the camera sensor produces 12-channel frames. It does not
classify anything.

Run from the repository root, with one hand in front of the camera:

    .venv/bin/python scripts/camera_check.py
    .venv/bin/python scripts/camera_check.py --show       (preview window, press q to quit)
    .venv/bin/python scripts/camera_check.py --seconds 10

Try a flat open hand (flex values near 0), then a fist (flex values near 1).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")  # hide MediaPipe start-up messages
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signtalk.sensors.camera import CameraSource  # noqa: E402

SHORT = ["thumb", "index", "middle", "ring", "pinky", "ax", "ay", "az", "gx", "gy", "gz", "touch"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Print camera frames as 12 glove-shaped channels.")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--every", type=int, default=6, help="print every Nth frame with a hand")
    parser.add_argument("--show", action="store_true", help="show a preview window")
    args = parser.parse_args()

    counts = {"images": 0}
    stop = {"now": False}
    start = time.monotonic()

    class TimeUp(Exception):
        """Raised from the image callback, which runs even when no hand is seen."""

    def on_image(image, hand_points):
        counts["images"] += 1
        if stop["now"] or time.monotonic() - start > args.seconds:
            raise TimeUp
        if not args.show:
            return
        import cv2

        if hand_points is not None:
            h, w = image.shape[:2]
            for p in hand_points:
                cv2.circle(image, (int(p.x * w), int(p.y * h)), 4, (0, 255, 0), -1)
        cv2.putText(image, "CAMERA STAND-IN, NOT THE GLOVE", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("SignTalk camera check (q to quit)", image)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            stop["now"] = True

    source = CameraSource(on_image=on_image)
    print("Camera sensor check. The webcam is a stand-in for the glove.")
    print(f"Reading for {args.seconds:g} seconds. Hold one hand in view.\n")
    print(f"{'time':>6}  " + " ".join(f"{s:>6}" for s in SHORT))

    hands = 0
    start = time.monotonic()
    frames = source.frames()
    try:
        for frame in frames:
            hands += 1
            if hands % args.every == 1 or args.every == 1:
                print(f"{frame.timestamp:6.2f}  " + " ".join(f"{v:6.2f}" for v in frame.vector))
    except (TimeUp, KeyboardInterrupt):
        pass
    finally:
        frames.close()

    elapsed = time.monotonic() - start
    print(f"\nCamera images: {counts['images']} in {elapsed:.1f} s "
          f"({counts['images'] / elapsed:.0f} per second). Images with a hand: {hands}.")
    if hands == 0:
        print("No hand was found. Check the lighting and that one hand is fully in view.")


if __name__ == "__main__":
    main()

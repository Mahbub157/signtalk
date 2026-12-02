"""Measure how reliably the webcam finds a still hand, and suggest why it misses.

The webcam is a stand-in for the glove, not the product. This script checks
whether the camera sensor is reliable enough to record training data.

What to do while it runs: sit as you would for recording, hold one open
hand still and fully in frame, about an arm's length from the camera, and
keep it there for the whole run (about 25 seconds). A preview window shows
what the camera sees.

It runs two phases of 10 seconds each, reopening the camera for each:
    1. MediaPipe's default confidence setting (0.5).
    2. A lower confidence setting (0.3), to see if the hand is being found
       but rejected as uncertain.
The first 2 seconds of each phase are ignored while the camera adjusts its
exposure, and reported separately.

For every camera image it records whether a hand was found, how bright the
image is, how sharp it is, and (when found) how big the hand is, where it
sits in the frame and how bright the hand itself is. The report ends with
likely causes and what to change.

Run from the repository root, in Terminal (which needs camera permission):

    .venv/bin/python scripts/camera_diagnostic.py
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signtalk.sensors.camera import CameraSource  # noqa: E402

WARMUP_SECONDS = 2.0

# Thresholds used for the diagnosis. Brightness is the average pixel value
# from 0 (black) to 255 (white). Sharpness is the variance of the image's
# edges (Laplacian); lower means blurrier. These are rules of thumb.
DARK_BRIGHTNESS = 70
BRIGHT_BRIGHTNESS = 200
BACKLIT_RATIO = 0.7  # hand region darker than 70 percent of the whole image
BLURRY_SHARPNESS = 30
SMALL_HAND_AREA = 0.04  # hand box under 4 percent of the image
EDGE_MARGIN = 0.02  # hand box within 2 percent of the image border


class _PhaseDone(Exception):
    pass


def run_phase(seconds: float, min_confidence: float, show: bool) -> dict:
    import cv2

    samples: list[dict] = []
    start = time.monotonic()

    def on_image(image, hand_points):
        elapsed = time.monotonic() - start
        if elapsed > WARMUP_SECONDS + seconds:
            raise _PhaseDone
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        sample = {
            "t": elapsed,
            "hand": hand_points is not None,
            "brightness": float(gray.mean()),
            "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        }
        h, w = gray.shape
        if hand_points is not None:
            xs = [p.x for p in hand_points]
            ys = [p.y for p in hand_points]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            sample["area"] = max(0.0, (x1 - x0) * (y1 - y0))
            sample["edge"] = (
                x0 < EDGE_MARGIN or y0 < EDGE_MARGIN or x1 > 1 - EDGE_MARGIN or y1 > 1 - EDGE_MARGIN
            )
            px0, px1 = int(max(0, x0) * w), int(min(1, x1) * w)
            py0, py1 = int(max(0, y0) * h), int(min(1, y1) * h)
            if px1 > px0 and py1 > py0:
                sample["hand_brightness"] = float(gray[py0:py1, px0:px1].mean())
            if show:
                for p in hand_points:
                    cv2.circle(image, (int(p.x * w), int(p.y * h)), 4, (0, 255, 0), -1)
        samples.append(sample)
        if show:
            phase = "adjusting" if elapsed < WARMUP_SECONDS else "measuring"
            cv2.putText(image, f"Hold one open hand still ({phase})", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow("SignTalk camera diagnostic", image)
            cv2.waitKey(1)

    frames = CameraSource(on_image=on_image, min_confidence=min_confidence).frames()
    try:
        for _ in frames:
            pass
    except _PhaseDone:
        pass
    finally:
        frames.close()
    return {"min_confidence": min_confidence, "samples": samples, "seconds": seconds}


def summarise(phase: dict) -> dict:
    samples = phase["samples"]
    warm = [s for s in samples if s["t"] < WARMUP_SECONDS]
    steady = [s for s in samples if s["t"] >= WARMUP_SECONDS]
    hands = [s for s in steady if s["hand"]]

    def rate(group):
        return sum(s["hand"] for s in group) / len(group) if group else 0.0

    per_second = []
    for sec in range(int(phase["seconds"])):
        lo = WARMUP_SECONDS + sec
        group = [s for s in steady if lo <= s["t"] < lo + 1]
        per_second.append(rate(group))

    # Longest run of consecutive images with no hand.
    longest = current = 0
    for s in steady:
        current = 0 if s["hand"] else current + 1
        longest = max(longest, current)

    fps = len(steady) / phase["seconds"] if steady else 0.0
    return {
        "min_confidence": phase["min_confidence"],
        "images": len(steady),
        "fps": fps,
        "rate": rate(steady),
        "warmup_rate": rate(warm),
        "per_second": per_second,
        "longest_gap_s": longest / fps if fps else 0.0,
        "brightness": statistics.mean(s["brightness"] for s in steady) if steady else 0.0,
        "sharpness": statistics.median(s["sharpness"] for s in steady) if steady else 0.0,
        "hand_area": statistics.median(s["area"] for s in hands) if hands else None,
        "edge_fraction": (sum(s["edge"] for s in hands) / len(hands)) if hands else None,
        "hand_brightness": (
            statistics.mean(s["hand_brightness"] for s in hands if "hand_brightness" in s)
            if any("hand_brightness" in s for s in hands) else None
        ),
    }


def print_summary(r: dict) -> None:
    pct = lambda v: f"{100 * v:.0f}%"  # noqa: E731
    print(f"  Confidence setting {r['min_confidence']}: hand found in "
          f"{pct(r['rate'])} of {r['images']} images ({r['fps']:.0f} per second)")
    print(f"    During the {WARMUP_SECONDS:g} s camera warm-up (not counted): {pct(r['warmup_rate'])}")
    print("    Each second: " + " ".join(pct(v) for v in r["per_second"]))
    print(f"    Longest stretch with no hand: {r['longest_gap_s']:.1f} s")
    print(f"    Image brightness: {r['brightness']:.0f} of 255.  Sharpness: {r['sharpness']:.0f}")
    if r["hand_area"] is not None:
        print(f"    Hand size: {pct(r['hand_area'])} of the image.  "
              f"Touching the edge: {pct(r['edge_fraction'])} of detections.  "
              f"Hand brightness: {r['hand_brightness']:.0f}")


def diagnose(default: dict, low: dict) -> list[str]:
    """Plain-language likely causes, most important first."""
    causes = []
    if default["rate"] >= 0.95:
        causes.append(
            f"The camera finds a still hand {100 * default['rate']:.0f}% of the time. Framing "
            "and lighting are fine. A low rate during recording would come from movement or "
            "hand shapes (such as a fist) that hide the fingers, not from the setup."
        )
    if default["brightness"] < DARK_BRIGHTNESS:
        causes.append(f"Too dark (brightness {default['brightness']:.0f}). Add a light in front "
                      "of you, facing your hand. Overhead light alone is often not enough.")
    if default["brightness"] > BRIGHT_BRIGHTNESS:
        causes.append(f"Overexposed (brightness {default['brightness']:.0f}). Move away from "
                      "direct sunlight or a bright lamp aimed at the camera.")
    hb = default["hand_brightness"]
    if hb is not None and hb < BACKLIT_RATIO * default["brightness"]:
        causes.append(f"Backlit: your hand ({hb:.0f}) is much darker than the scene "
                      f"({default['brightness']:.0f}). A window or lamp is probably behind "
                      "you. Face the light source instead.")
    if default["sharpness"] < BLURRY_SHARPNESS:
        causes.append(f"Blurry images (sharpness {default['sharpness']:.0f}). Clean the lens, "
                      "add light (dim light makes the camera use slower, blurrier exposures), "
                      "and keep the hand still.")
    if default["hand_area"] is not None and default["hand_area"] < SMALL_HAND_AREA:
        causes.append(f"Hand is small in the frame ({100 * default['hand_area']:.0f}% of the "
                      "image). Move it closer, to about 40 to 60 cm from the camera.")
    if default["edge_fraction"] is not None and default["edge_fraction"] > 0.2:
        causes.append("Hand is often cut off at the edge of the image. Move it toward the "
                      "center so the wrist and all fingertips are visible.")
    if default["warmup_rate"] < 0.5 * max(default["rate"], 0.01):
        causes.append("The first 2 seconds after the camera opens find far fewer hands while "
                      "exposure adjusts. collect.py already discards its countdown period, so "
                      "this does not affect recordings.")
    if low["rate"] - default["rate"] >= 0.15:
        causes.append(f"Lowering the confidence setting from 0.5 to 0.3 raised detection from "
                      f"{100 * default['rate']:.0f}% to {100 * low['rate']:.0f}%. MediaPipe sees "
                      "the hand but is unsure of it. Improving light usually fixes this; "
                      "recording at 0.3 is a fallback.")
    if default["rate"] == 0:
        causes.append("No hand was found at all. Check that the preview window shows your "
                      "hand, and that the camera is not covered or pointed away.")
    if not causes:
        causes.append("No single cause stood out. Detection varied over time; compare the "
                      "per-second rates above with what you were doing.")
    return causes


def main() -> None:
    parser = argparse.ArgumentParser(description="Camera hand detection diagnostic.")
    parser.add_argument("--seconds", type=float, default=10.0, help="measured seconds per phase")
    parser.add_argument("--no-show", action="store_true", help="no preview window")
    args = parser.parse_args()

    print("Camera diagnostic. The webcam is a stand-in for the glove.")
    print("Hold one OPEN hand STILL, fully in frame, about an arm's length away.")
    print(f"Two phases of {WARMUP_SECONDS + args.seconds:g} s each. Starting in 3 seconds...")
    time.sleep(3)

    results = []
    for confidence in (0.5, 0.3):
        print(f"\nPhase {len(results) + 1}: confidence setting {confidence}. Keep your hand still.")
        results.append(summarise(run_phase(args.seconds, confidence, not args.no_show)))

    print("\nResults")
    for r in results:
        print_summary(r)
    print("\nLikely causes and what to change")
    for i, cause in enumerate(diagnose(results[0], results[1]), 1):
        print(f"  {i}. {cause}")


if __name__ == "__main__":
    main()

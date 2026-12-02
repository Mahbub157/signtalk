"""Live webcam to speech: sign letters at the camera, hear the words.

    webcam -> features -> classifier -> assembler -> speech

The webcam is a stand-in for the glove, not the product. It is used to test
the classifier, letter assembly and speech on real hands. Nothing here has
run on glove hardware.

How to sign:
    Hold each letter still for about one second, until it is printed. Move
    to the next letter. To end a word, either drop your hand out of view or
    keep it relaxed between letters for one second. The word is then spoken.
    Letters available: A B C L Y. To repeat a letter (the L in "BALL"),
    relax the hand between the two, or the second is not counted.

The model is the one trained by `python -m signtalk.model.train_camera`
on one person's recordings (data/models/camera_gesture_model.joblib). It
has only been tested on that person. It scored 0.199 on other people's
hands in a public dataset, mostly because that dataset uses a different
coordinate format (docs/results/public_landmarks_eval.md). Expect it to work
best for the person who recorded the training data, in similar light.

Run from the repository root, in Terminal (which needs camera permission):

    .venv/bin/python scripts/live_demo.py
    .venv/bin/python scripts/live_demo.py --mute --seconds 30
    .venv/bin/python scripts/live_demo.py --no-show

Press q in the preview window, or Ctrl+C in Terminal, to stop.

Replay mode (no camera needed):

    .venv/bin/python scripts/live_demo.py --replay "CAB LAB" --mute

This feeds recorded webcam frames through the same pipeline instead of the
live camera. It uses only the last 30 percent of each recording, the part
the model did not train on, with 1.5 seconds of "no hand" between words.
Each letter is about 3 seconds of held frames, so this is easier than live
signing: it shows the pieces connect, not how well live signing works.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signtalk.assembler import Assembler  # noqa: E402
from signtalk.model.classify import Classifier  # noqa: E402
from signtalk.sensors.base import SensorFrame  # noqa: E402
from signtalk.sensors.synthetic import CHANNEL_NAMES  # noqa: E402
from signtalk.speech import speak  # noqa: E402

MODEL_PATH = Path("data/models/camera_gesture_model.joblib")
CAMERA_DIR = Path("data/camera")
REPLAY_FPS = 30.0
REPLAY_GAP_SECONDS = 1.5
HELD_OUT_FROM = 0.7  # replay uses frames after this share of each recording


class Speaker:
    """Speaks words one after another without blocking the camera loop."""

    def __init__(self, mute: bool) -> None:
        self.mute = mute
        self.queue: deque[str] = deque()
        self.process = None

    def say(self, word: str) -> None:
        if not self.mute:
            self.queue.append(word)
            self.poll()

    def poll(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return  # still speaking the previous word
        if self.queue:
            self.process = speak(self.queue.popleft().lower(), wait=False)

    def finish(self) -> None:
        while self.queue or (self.process is not None and self.process.poll() is None):
            self.poll()
            time.sleep(0.05)


class LivePipeline:
    """Frames in, letters and words out. Knows nothing about the camera.

    on_frame(frame, now) for each frame with a hand; on_no_hand(now) for
    each camera image without one. `now` is seconds on one clock.
    """

    def __init__(self, clf: Classifier, speaker: Speaker) -> None:
        self.clf = clf
        self.asm = Assembler()
        self.speaker = speaker
        self.window: deque = deque(maxlen=clf.window_size)
        self.since_prediction = 0
        self.last_label, self.last_confidence = "", 0.0
        self.letters_seen: list[str] = []
        self.words: list[str] = []
        self.predictions = 0

    def _handle(self, event, now: float) -> None:
        if event is None:
            return
        if event.kind == "letter":
            self.letters_seen.append(event.text)
            print(f"{now:7.2f}s  letter {event.text}   (word so far: {self.asm.current_word})", flush=True)
        elif event.kind == "word":
            self.words.append(event.text)
            print(f'{now:7.2f}s  word "{event.text}"' + ("" if self.speaker.mute else "  (speaking)"), flush=True)
            self.speaker.say(event.text)

    def on_frame(self, frame: SensorFrame, now: float) -> None:
        self.window.append(frame)
        self.since_prediction += 1
        if len(self.window) == self.clf.window_size and self.since_prediction >= self.clf.window_step:
            self.since_prediction = 0
            self.last_label, self.last_confidence = self.clf.predict(list(self.window))
            self.predictions += 1
            self._handle(self.asm.update(self.last_label, self.last_confidence, now), now)
        self.speaker.poll()

    def on_no_hand(self, now: float) -> None:
        # Frames on either side of a gap are not consecutive, so start a fresh window.
        self.window.clear()
        self.since_prediction = 0
        self.last_label, self.last_confidence = "", 0.0
        self._handle(self.asm.tick(now), now)
        self.speaker.poll()

    def finish(self, now: float) -> None:
        self._handle(self.asm.flush(now), now)


def load_model(path: Path) -> Classifier:
    if not path.exists():
        sys.exit(f"No camera model at {path}. Train one with: "
                 ".venv/bin/python -m signtalk.model.train_camera")
    clf = Classifier.load(path)
    if clf.data_source != "camera":
        sys.exit(f"{path} was trained on {clf.data_source} data. The live camera gives 3-D world "
                 "points, so it needs the model trained on 3-D camera data.")
    return clf


def run_live(pipeline: LivePipeline, show: bool, seconds: float | None) -> None:
    from signtalk.sensors.camera import CameraSource

    class Stop(Exception):
        pass

    start = time.monotonic()
    images = 0

    def on_image(image, hand_points):
        nonlocal images
        images += 1
        now = time.monotonic() - start
        if hand_points is None:
            pipeline.on_no_hand(now)
        if seconds is not None and now >= seconds:
            raise Stop
        if not show:
            return
        import cv2

        h, w = image.shape[:2]
        for p in hand_points or []:
            cv2.circle(image, (int(p.x * w), int(p.y * h)), 4, (0, 255, 0), -1)
        guess = (f"{pipeline.last_label} {pipeline.last_confidence:.2f}"
                 if pipeline.last_label else "no hand")
        cv2.putText(image, f"sees: {guess}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.putText(image, f"word: {pipeline.asm.current_word}", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        spoken = pipeline.words[-1] if pipeline.words else ""
        cv2.putText(image, f"last spoken: {spoken}", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.putText(image, "CAMERA STAND-IN, NOT THE GLOVE. q to quit", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("SignTalk live", image)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            raise Stop

    try:
        for frame in CameraSource(on_image=on_image).frames():
            pipeline.on_frame(frame, time.monotonic() - start)
    except (Stop, KeyboardInterrupt):
        pass
    finally:
        if show:
            import cv2

            cv2.destroyAllWindows()
    elapsed = time.monotonic() - start
    pipeline.finish(elapsed)
    print(f"\nCamera images: {images} in {elapsed:.1f} s. Predictions: {pipeline.predictions}.")


def held_out_frames(letter: str) -> list[list[float]]:
    """Last 30 percent of the first recording of a letter (not used in training)."""
    files = sorted((CAMERA_DIR / letter).glob("*.csv"))
    if not files:
        sys.exit(f"No recordings of {letter} in {CAMERA_DIR}.")
    with files[0].open() as f:
        rows = list(csv.DictReader(f))
    return [[float(r[ch]) for ch in CHANNEL_NAMES] for r in rows[int(len(rows) * HELD_OUT_FROM):]]


def run_replay(pipeline: LivePipeline, text: str) -> None:
    words = text.upper().split()
    print("REPLAY of recorded webcam frames, not the live camera. Held-out part of each recording.")
    print(f"Signing: {' '.join(words)}\n")
    t, step = 0.0, 1.0 / REPLAY_FPS
    for word in words:
        for i, letter in enumerate(word):
            if i > 0:
                # Pass through recorded movement between letters, held-out part only.
                for v in held_out_frames("TRANSITION")[:15]:
                    t += step
                    pipeline.on_frame(SensorFrame(t, v, "camera-replay"), t)
            for v in held_out_frames(letter):
                t += step
                pipeline.on_frame(SensorFrame(t, v, "camera-replay"), t)
        gap_end = t + REPLAY_GAP_SECONDS
        while t < gap_end:
            t += step
            pipeline.on_no_hand(t)
    pipeline.finish(t)
    print(f"\nSigned: {' '.join(words)}")
    print(f"Heard:  {' '.join(pipeline.words)}")
    print(f"Predictions: {pipeline.predictions}. Letters committed: {''.join(pipeline.letters_seen)}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Live webcam to speech. Camera stand-in, not the glove.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--mute", action="store_true", help="print words instead of speaking them")
    parser.add_argument("--no-show", action="store_true", help="no preview window")
    parser.add_argument("--seconds", type=float, default=None, help="stop after this long")
    parser.add_argument("--replay", metavar="TEXT", default=None,
                        help="feed recorded frames spelling TEXT instead of using the camera")
    args = parser.parse_args()

    clf = load_model(args.model)
    speaker = Speaker(args.mute)
    pipeline = LivePipeline(clf, speaker)
    if args.replay:
        bad = sorted({c for c in args.replay.upper() if c not in clf.classes and not c.isspace()})
        if bad:
            sys.exit(f"Letters {bad} are not in the model. Use: {' '.join(c for c in clf.classes if len(c) == 1)}")
        run_replay(pipeline, args.replay)
    else:
        print("SignTalk live. Sensor: MacBook webcam, a STAND-IN for the glove.")
        print("Hold each letter about one second. Drop your hand or relax for one second to end a word.")
        print("Letters: A B C L Y. Press q in the preview window or Ctrl+C to stop.\n")
        run_live(pipeline, show=not args.no_show, seconds=args.seconds)
        print(f"Words: {' '.join(pipeline.words) or '(none)'}")
    speaker.finish()


if __name__ == "__main__":
    main()

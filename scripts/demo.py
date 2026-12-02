"""End-to-end SignTalk demo: synthetic gestures in, spoken words out.

This runs every stage of the pipeline in order:

    synthetic sensor -> features -> classifier -> assembler -> speech

The synthetic sensor signs the words you give it, one letter at a time, at
50 frames per second in real time. The classifier sees only the sensor
readings, never the intended letters. The assembler turns its predictions
into words, and each finished word is spoken through the Mac's speakers.
Between words the hand is out of view for 2 seconds, which ends the word.

The sensor is synthetic. No glove exists yet, and nothing here has run on
hardware. Available letters: A B C L Y.

Run from the repository root:

    .venv/bin/python scripts/demo.py
    .venv/bin/python scripts/demo.py --text "BAY CAB"
    .venv/bin/python scripts/demo.py --fast --mute     (no waiting, no sound)
    .venv/bin/python scripts/demo.py --audio-dir out   (save speech to files)

--audio-dir writes each spoken word to its own audio file with `say -o`
instead of playing it, plus timeline.json giving the wall-clock time each
word was spoken. macOS screen recording does not capture system audio, so
these files are used to add the speech to a recorded video afterwards.

If no trained model exists yet, the demo trains one first (about 10 seconds).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signtalk.assembler import Assembler  # noqa: E402
from signtalk.model.classify import DEFAULT_MODEL_PATH, Classifier  # noqa: E402
from signtalk.sensors.synthetic import PROTOTYPES, SyntheticSource  # noqa: E402
from signtalk.speech import speak  # noqa: E402

GAP_SECONDS = 2.0  # hand out of view between words
TICK_SECONDS = 0.1  # how often the assembler is told time has passed during a gap


def ensure_model() -> Classifier:
    """Load the trained model, training one first if none exists."""
    if not DEFAULT_MODEL_PATH.exists():
        print("No trained model found. Training one on synthetic data (about 10 seconds)...")
        from signtalk.model.train import save, train

        save(train(), DEFAULT_MODEL_PATH)
    return Classifier.load(DEFAULT_MODEL_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic gestures in, spoken words out.")
    parser.add_argument("--text", default="CAB CLAY BAY", help="words to sign, letters A B C L Y")
    parser.add_argument("--fast", action="store_true", help="do not wait in real time")
    parser.add_argument("--mute", action="store_true", help="print words instead of speaking them")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--audio-dir", type=Path, default=None,
                        help="write each spoken word to an audio file here instead of playing it")
    args = parser.parse_args()
    timeline: list[dict] = []
    if args.audio_dir:
        args.audio_dir.mkdir(parents=True, exist_ok=True)

    words = args.text.upper().split()
    bad = sorted({c for w in words for c in w if c not in PROTOTYPES})
    if bad:
        sys.exit(f"Letters {bad} are not available. Use only: {' '.join(PROTOTYPES)}")

    clf = ensure_model()
    asm = Assembler()
    source = SyntheticSource(seed=args.seed, realtime=not args.fast)
    window: deque = deque(maxlen=clf.window_size)
    spoken: list[str] = []
    speaking = None

    def on_word(word: str) -> None:
        nonlocal speaking
        spoken.append(word)
        print(f'   word: "{word}"' + ("" if args.mute else "  (speaking)"), flush=True)
        if args.audio_dir and not args.mute:
            path = args.audio_dir / f"{len(spoken):02d}_{word.lower()}.aiff"
            timeline.append({"word": word, "file": path.name, "wall_time": time.time()})
            speak(word.lower(), output_file=str(path))
        elif not args.mute:
            if speaking is not None:
                speaking.wait()  # do not talk over the previous word
            speaking = speak(word.lower(), wait=False)

    print("SignTalk demo. Sensor: SYNTHETIC (not a glove, no hardware involved).")
    print(f"Model trained on: {clf.data_source} data.  Signing: {' '.join(words)}\n")

    t = 0.0
    frames_seen = 0
    for word in words:
        print(f"Signing {word}:", end="", flush=True)
        window.clear()
        since_last_prediction = 0
        # The labels are thrown away here. Only the sensor readings go on.
        for frame, _label in source.scripted_labelled_frames(word, start_time=t):
            frames_seen += 1
            window.append(frame)
            since_last_prediction += 1
            if len(window) < clf.window_size or since_last_prediction < clf.window_step:
                continue
            since_last_prediction = 0
            label, confidence = clf.predict(list(window))
            event = asm.update(label, confidence, frame.timestamp)
            if event and event.kind == "letter":
                print(f" {event.text}", end="", flush=True)
            t = frame.timestamp
        print()

        # Hand out of view: no frames arrive, time still passes.
        gap_end = t + GAP_SECONDS
        while t < gap_end:
            t += TICK_SECONDS
            if not args.fast:
                time.sleep(TICK_SECONDS)
            event = asm.tick(t)
            if event and event.kind == "word":
                on_word(event.text)

    leftover = asm.flush(t)
    if leftover:
        on_word(leftover.text)
    if speaking is not None:
        speaking.wait()

    print(f"\nSigned: {' '.join(words)}")
    print(f"Spoken: {' '.join(spoken)}")
    print(f"Frames processed: {frames_seen}")
    if args.audio_dir:
        (args.audio_dir / "timeline.json").write_text(json.dumps(timeline, indent=2) + "\n")


if __name__ == "__main__":
    main()

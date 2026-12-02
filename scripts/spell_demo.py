"""Spell scripted words through the classifier and assembler, and print the result.

For each word, the synthetic sensor signs the letters in order. The classifier
labels every window, and the assembler turns that run of labels into letters.
Between words the hand is out of view for two seconds, so the word timeout
ends the word.

The printout shows the debouncing: dozens of raw predictions per word become
one committed letter per letter signed.

Run from the repository root (train the model first if you have not):

    .venv/bin/python -m signtalk.model.train
    .venv/bin/python scripts/spell_demo.py
    .venv/bin/python scripts/spell_demo.py --text "BAY CLAY"

Synthetic data only. Available letters: A B C L Y. No glove exists yet.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signtalk.assembler import (  # noqa: E402
    CONFIDENCE_FLOOR,
    STABLE_PREDICTIONS,
    WORD_TIMEOUT_SECONDS,
    Assembler,
)
from signtalk.features import sliding_windows  # noqa: E402
from signtalk.model.classify import Classifier  # noqa: E402
from signtalk.sensors.synthetic import SyntheticSource  # noqa: E402

GAP_SECONDS = 2.0  # time with no hand in view between words
TICK_SECONDS = 0.1


def run_lengths(labels: list[str]) -> str:
    """Compress ["A", "A", "A", "B"] into "A x3, B x1"."""
    runs: list[list] = []
    for label in labels:
        if runs and runs[-1][0] == label:
            runs[-1][1] += 1
        else:
            runs.append([label, 1])
    return ", ".join(f"{('T' if l == 'TRANSITION' else l)} x{n}" for l, n in runs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Spell scripted words through the pipeline.")
    parser.add_argument("--text", default="CAB CLAY BAY", help="words using letters A B C L Y")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    clf = Classifier.load()
    asm = Assembler()
    source = SyntheticSource(seed=args.seed)
    print(f"Model trained on: {clf.data_source}.  Confidence floor {CONFIDENCE_FLOOR}, "
          f"stable predictions {STABLE_PREDICTIONS}, word timeout {WORD_TIMEOUT_SECONDS} s")
    print("(T = TRANSITION, the hand moving between letters)\n")

    words_out: list[str] = []
    t = 0.0
    for word in args.text.upper().split():
        frames = [f for f, _label in source.scripted_labelled_frames(word, start_time=t)]
        raw, low_conf, committed = [], 0, []

        for window in sliding_windows(frames, clf.window_size, clf.window_step):
            label, confidence = clf.predict(window)
            raw.append(label)
            low_conf += confidence < CONFIDENCE_FLOOR
            event = asm.update(label, confidence, window[-1].timestamp)
            if event and event.kind == "letter":
                committed.append(event.text)

        # Hand out of view: let time pass with nothing detected.
        t = frames[-1].timestamp
        end = t + GAP_SECONDS
        finished = None
        while t < end and finished is None:
            t += TICK_SECONDS
            finished = asm.tick(t)
        t = end

        print(f'Signed "{word}"')
        print(f"  raw predictions ({len(raw)}, {low_conf} below floor): {run_lengths(raw)}")
        print(f"  committed letters: {' '.join(committed) or '(none)'}")
        if finished:
            print(f'  word ended by timeout at {finished.timestamp:.1f} s: "{finished.text}"')
            words_out.append(finished.text)
        print()

    leftover = asm.flush(t)
    if leftover:
        words_out.append(leftover.text)

    print(f"Signed:    {args.text.upper()}")
    print(f"Assembled: {' '.join(words_out)}")


if __name__ == "__main__":
    main()

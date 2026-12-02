"""Train on 3-D points and on 2-D points, then test both on the public data.

Question: if the model is trained in the same coordinate format as the
public dataset (2-D image points), does it do better on other people's
hands than a model trained on 3-D world points?

Only letters A and B have 2-D points saved (sessions recorded with
`scripts/collect.py <letter> --save-landmarks`, in data/camera_landmarks/).
C, L, Y and TRANSITION were recorded before that option existed, and no
further recording was made. So this is a two-letter test. Chance level is
0.5, not 0.2, and the result cannot be compared directly with the
five-letter 0.199 in docs/results/public_landmarks_eval.md.

What is compared:
    Two models are trained on exactly the same frames, with the same
    settings (signtalk.model.train_camera.train, first 70 percent of each
    session trains). The only difference is how the 12 channels are
    computed: from 3-D world points, or from 2-D image points. Both models
    can only answer A or B. Each is tested on every public A and B sample,
    each single frame repeated 10 times to fill a window.

Handedness: MediaPipe reported our right hand as "Left" in every frame,
because our images are not mirrored. The public dataset does not record
handedness. Handedness flips the sideways orientation channels, so the
public samples are scored both ways and both results are reported. Treating
them as right hands is the setting used in the earlier five-letter test.

The webcam is a stand-in for the glove. Nothing here involves glove data.

Run from the repository root:

    .venv/bin/python scripts/two_letter_2d_test.py

Writes docs/results/two_letter_2d_test.txt.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signtalk.model.classify import Classifier  # noqa: E402
from signtalk.model.train_camera import LANDMARK_DATA_DIR, train  # noqa: E402
from signtalk.sensors.camera import landmarks_to_vector  # noqa: E402

PUBLIC_DIR = Path("data/external/asl_alphabet_hand_landmarks/landmarks")
RESULT_PATH = Path("docs/results/two_letter_2d_test.txt")
LETTERS = ("A", "B")


def public_samples() -> list[tuple[str, np.ndarray]]:
    samples = []
    for letter in LETTERS:
        files = sorted((PUBLIC_DIR / letter).glob("*.npy"))
        if not files:
            raise FileNotFoundError(f"No public samples for {letter} in {PUBLIC_DIR}. See data/README.md.")
        samples += [(letter, np.load(f, allow_pickle=False).astype(float).reshape(21, 3)) for f in files]
    return samples


def score(clf: Classifier, samples, is_left: bool) -> dict:
    per = {l: [0, 0] for l in LETTERS}  # correct, total
    for letter, points in samples:
        vector, _ = landmarks_to_vector(points, is_left, None, 0.0)
        label, _conf = clf.predict([vector] * clf.window_size)
        per[letter][0] += label == letter
        per[letter][1] += 1
    correct = sum(c for c, _ in per.values())
    total = sum(t for _, t in per.values())
    return {"accuracy": correct / total, "correct": correct, "total": total, "per": per}


def main() -> None:
    samples = public_samples()
    out: list[str] = []
    say = out.append
    say("Two-letter test: train on 3-D points vs 2-D points, test on public data.")
    say("Webcam stand-in, not glove data. Letters A and B only; chance level is 0.50.")
    say("Training data: one person, one session per letter, data/camera_landmarks/.")
    say(f"Public test data: {len(samples)} samples of A and B from "
        "borisgraudt/asl-alphabet-hand-landmarks (CC0), each frame repeated 10 times.\n")

    lowest = 1.0
    for coords, name in (("world", "3-D world points"), ("image", "2-D image points")):
        r = train(LANDMARK_DATA_DIR, set(), coords=coords)
        clf = Classifier(r)
        say(f"Model trained on {name}: same-session time split {r['accuracy']:.3f} "
            f"on {len(r['y_test'])} windows of our own hand.")
        for is_left, hand in ((False, "public hands treated as right hands"),
                              (True, "public hands treated as left hands")):
            s = score(clf, samples, is_left)
            lowest = min(lowest, s["accuracy"])
            per = ", ".join(f"{l} {c} of {t}" for l, (c, t) in s["per"].items())
            say(f"  Public data, {hand}: {s['accuracy']:.3f} ({s['correct']} of {s['total']}; {per})")
        say("")

    if lowest >= 0.95:
        say("Reading: both models separate public A from public B in every setting. The test")
        say("cannot tell the two formats apart, because a fist and an open hand differ in every")
        say("format. It also cannot reproduce the five-letter failure: the five-letter 3-D model")
        say("answered TRANSITION for all 404 public A samples (docs/results/public_landmarks_eval.md),")
        say("and these two-letter models have no TRANSITION answer. Whether training in 2-D fixes")
        say("the five-letter result needs 2-D recordings of C, L, Y and TRANSITION, which do not exist.")
        say("")
    say("Limits: two letters, one person, one short session per letter. Chance is 0.50.")
    say("This does not show how a five-letter model would do in 2-D.")
    text = "\n".join(out) + "\n"
    print(text)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(text)
    print(f"Wrote {RESULT_PATH}")


if __name__ == "__main__":
    main()

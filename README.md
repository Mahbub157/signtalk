# SignTalk

## What this is

SignTalk is a planned wearable glove that reads sign-language hand shapes and speaks them aloud. The goal is that a Deaf or non-verbal signer can be understood by someone who does not sign.

This repository is the software only. The glove for this version has not been built. An ESP32-S3 Sense board and two starter kits were received. The board was connected to a computer but never flashed. The flex sensors, motion sensor and contact switch were never purchased. No data has ever been recorded from a glove.

The software is built so that the sensor can be swapped. Every sensor produces the same 12 numbers per reading, in the layout planned for the glove: 5 finger bend values, 6 motion values and 1 thumb contact value. The later stages (features, classifier, letter assembly, speech) do not know which sensor produced the numbers. Two stand-in sensors exist today: invented data, and the MacBook webcam. The webcam is a substitute for the glove, not the product.

## What currently runs

Every number below comes from a file in this repository. The last column says which.

| What runs | Result | Source |
|---|---|---|
| End-to-end demo on invented data: sensor, features, classifier, letter assembly, speech | Signs "CAB CLAY BAY" and speaks all three words correctly. 370 frames, 17.1 seconds in real time. | `docs/results/demo_realtime.txt` |
| Classifier on invented data | 0.871 accuracy on 599 test windows from a separate stream. All errors are a letter confused with the movement between letters. No letter was confused with another letter. | `docs/results/synthetic_training.txt` |
| Letter assembly | 21 raw predictions for "CAB" became exactly 3 letters. | `docs/results/spell_demo.txt` |
| Speech | Speaks text through the Mac's built-in `say` command. No internet or API key. | `signtalk/speech.py` |
| Webcam stand-in sensor | Turns 21 tracked hand points into the same 12 glove-shaped numbers. 30 images per second. A still hand was found in 299 of 299 images. | `signtalk/sensors/camera.py` |
| Webcam recordings | 8 sessions, one person: letters A, B, C, L and Y, plus movement between letters. 3,882 frames, every one with a hand detected. | `docs/results/camera_sessions.txt` |
| Classifier on webcam data, same person | 0.988 accuracy (83 of 84 test windows). This is a same-session time split: the model trained on the first 70 percent of each recording and was tested on the last 30 percent. The figure is optimistic because training and test frames come from the same recording. | `docs/results/camera_same_session.txt` |
| Webcam pipeline to speech, replayed | Recorded webcam frames (the held-out last 30 percent of each recording) fed through features, classifier, letter assembly and speech spelled "CAB LAB BAY CLAY" correctly: 4 of 4 words, 13 of 13 letters. This is a replay, not live signing. | `docs/results/live_demo_replay.txt`, `scripts/live_demo.py` |

## What does not work

- **There is no glove.** The glove sensors were never purchased, the board was never flashed, and no glove firmware has been written. Nothing here has run on glove hardware. See `docs/hardware-status.md`.
- **The webcam model fails on a public dataset, mainly because of a data format mismatch.** On 2,015 samples from a public dataset recorded by other people on other cameras, it scored 0.199. That is the same as guessing one of five letters at random. The model was trained on 3-D hand points in meters. The public files store 2-D points measured as a share of the image. When our own hand was read in the 2-D format, its finger values moved to within 0.03 to 0.04 of the public values, closing 80 percent of the gap. This was measured on letters A and B only, one session each. So the low score mainly reflects the format mismatch. Whether the model works on other people once both sides use the same format has not been tested. A two-letter attempt (A and B only, the letters with 2-D recordings) scored 804 of 804 in both formats, which does not settle it (`docs/results/two_letter_2d_test.txt`). See `docs/results/public_landmarks_eval.md` and `docs/results/coordinate_comparison.txt`.
- **Live recognition is not yet reliable.** `scripts/live_demo.py` connects the webcam to the classifier, letter assembly and speech. In three live runs, 281.9 seconds in total, every letter it committed was spoken, but it committed only 8 letters and no word grew longer than one letter. The signer had no ASL training. The intended letters were not recorded, so there is no accuracy figure (`docs/results/live_demo_sessions.txt`).
- **Results on invented data say nothing about real signing.** The invented letter shapes are estimates, not measurements.
- **Five letters only.** A, B, C, L and Y. Words can only be spelled from these. A double letter is fragile: "BALL" came out as "BAL" in 1 of 10 runs (`docs/results/double_letter_ball.txt`).
- **Small amount of data.** About 10 seconds per letter, one person, one room, one day. C has 30 seconds.
- **The webcam measures the thumb poorly.** A folded thumb reads 0.45 on a 0 to 1 bend scale, where 1 is fully bent (`docs/results/camera_sessions.txt`, the B session).
- **macOS only.** Speech uses the Mac `say` command.

## How to run the demo

This needs a Mac with Python 3.12. Open Terminal and run these lines one at a time. The first line downloads the code. The second creates a private Python environment. The third installs the libraries. The fourth runs the demo, which speaks three words through the speakers.

```bash
git clone https://github.com/Mahbub157/signtalk.git && cd signtalk
```

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

```bash
.venv/bin/python scripts/demo.py
```

The first run trains the model on invented data, which takes about 10 seconds. To choose the words, use the letters A, B, C, L and Y:

```bash
.venv/bin/python scripts/demo.py --text "BAY CAB"
```

To see the raw predictions and how letter assembly filters them:

```bash
.venv/bin/python scripts/spell_demo.py
```

### Webcam scripts

These need the hand tracking model (7.8 MB, see `data/README.md`) and camera permission for Terminal (System Settings, Privacy and Security, Camera, then restart Terminal).

| Script | What it does |
|---|---|
| `scripts/camera_check.py --show` | Prints the 12 numbers from your hand for 5 seconds. |
| `scripts/camera_diagnostic.py` | Measures how often a still hand is found, and why it is missed. |
| `scripts/collect.py A` | Records 10 seconds of one letter for training. |
| `.venv/bin/python -m signtalk.model.train_camera` | Trains on the recordings and prints a confusion table. |
| `scripts/eval_public_landmarks.py` | Tests the webcam model on the public dataset. |
| `scripts/live_demo.py` | Live: sign letters at the webcam and hear the words. Press q to stop. |
| `scripts/live_demo.py --replay "CAB" --mute` | Same pipeline on recorded webcam frames, no camera needed. |

## Documents

- `docs/architecture.md`: how the stages fit together and why the sensor can be swapped.
- `docs/hardware-status.md`: what hardware was received, what was attempted and what failed.
- `docs/bill-of-materials.md`: parts received, parts planned, software used.
- `docs/results/`: the saved output behind every number in this file.
- `data/README.md`: recording formats and how to get the external files.

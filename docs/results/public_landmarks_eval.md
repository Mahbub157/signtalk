# Cross-subject test on public hand landmark data

**This is a cross-subject test on public data recorded by other people on other cameras. The model was trained only on one person's webcam recordings and never saw this dataset. Each public sample is a single frame, repeated 10 times to fill the model's 10-frame window.**

- Dataset: borisgraudt/asl-alphabet-hand-landmarks (Kaggle, version 1, CC0 1.0)
- Letters: A, B, C, L, Y. Samples: 2015.
- Model: `data/models/camera_gesture_model.joblib`, trained on camera recordings, not changed.
- Window: 10 copies of one frame.
- Date run: 2026-12-02. Script: `scripts/eval_public_landmarks.py`.

**Accuracy: 0.199** (400 of 2015 samples). Chance level for 5 letters is 0.20. Mean model confidence: 0.50.

| Letter | Samples | Correct | Recall |
|---|---|---|---|
| A | 404 | 0 | 0.000 |
| B | 400 | 400 | 1.000 |
| C | 403 | 0 | 0.000 |
| L | 405 | 0 | 0.000 |
| Y | 403 | 0 | 0.000 |

Confusion table (rows are the true letter, columns are the model's answer):

| true \ predicted | A | B | C | L | Y | TRANSITION |
|---|---|---|---|---|---|---|
| A | 0 | 0 | 0 | 0 | 0 | 404 |
| B | 0 | 400 | 0 | 0 | 0 | 0 |
| C | 0 | 319 | 0 | 0 | 21 | 63 |
| L | 0 | 0 | 0 | 0 | 0 | 405 |
| Y | 0 | 0 | 0 | 0 | 0 | 403 |

Control: the same single-frame repetition on our own held-out frames (last 30 percent of each session) scored 1.000 (626 of 626). The repetition is therefore not what makes the public data fail. The public hands produce channel values outside the ranges the model learned from one person on one webcam.

Cause: a later test, `scripts/compare_coordinates.py`, read our own hand in both coordinate systems on the same frames. Across letters (gaps added together), switching our hand to 2-D image points closes 80% of the gap: 0.31 in 3-D, 0.06 in 2-D. The 0.199 result therefore mainly reflects the format mismatch: the model was trained on 3-D points in meters, and the public files store 2-D image points. Whether the model works on other people once both sides use the same format has not been tested. Details: `docs/results/coordinate_comparison.txt`.

Differences between this data and the training data (see the script docstring):
single frames repeated, so gyroscope and within-window spread are 0;
image coordinates rather than 3-D meters; handedness unknown, all treated as right hands.

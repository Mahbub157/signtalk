# data/

Everything in this folder is ignored by git except this file. Recordings and
trained models stay on the machine that made them.

## data/models/

- `gesture_model.joblib`: the trained classifier, written by
  `.venv/bin/python -m signtalk.model.train`. Rebuilt in about 10 seconds.
- `hand_landmarker.task`: MediaPipe's hand tracking model (7.8 MB), needed
  only by the camera sensor. Download it with:

  ```bash
  cd /Volumes/Workspace/signtalk && curl -L -o data/models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
  ```

## data/camera/<label>/

Written by `scripts/collect.py`. The webcam is a stand-in for the glove, so
this is camera data, not glove data.

Each session makes two files with the same name, for example
`A_20261202-151500.csv` and `A_20261202-151500.json`.

The CSV has one row per camera image in which a hand was detected:

| column | meaning |
|---|---|
| `timestamp` | seconds since the camera opened |
| `label` | the gesture being held: A, B, C, L or Y, or TRANSITION for movement between letters |
| `flex_thumb` ... `flex_pinky` | finger bend, roughly 0 straight to 1 bent |
| `accel_x`, `accel_y`, `accel_z` | image "down" relative to the hand |
| `gyro_x`, `gyro_y`, `gyro_z` | hand rotation since the last frame, rad/s |
| `contact` | 1 if the thumb tip is within 2.5 cm of the index finger |

The channel order matches the planned glove. See
`signtalk/sensors/camera.py` for how each value is estimated.

The JSON records the session: label, length, camera images seen, frames
with a hand, the share with a hand, images per second and the confidence
setting.

`.venv/bin/python -m signtalk.model.train_camera` trains on these files and
saves `data/models/camera_gesture_model.joblib`. Its accuracy is a
same-session time split (first 70 percent of each session trains, last 30
percent tests). That figure is optimistic because training and test frames
come from the same recording. It does not measure accuracy on a new session
or a new person.

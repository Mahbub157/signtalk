# Architecture

## The main decision

The classifier never knows which sensor it is reading.

Every sensor turns its raw signal into the same shape of data: a `SensorFrame` holding a timestamp, 12 numbers and the sensor's name. Everything after the sensor only ever sees `SensorFrame`. A new sensor, such as the glove, needs one new file in `signtalk/sensors/`. The feature, classifier, assembly and speech code do not change.

```
  Synthetic        Camera          Glove
  (works)          (works)         (not built)
      \               |               /
       \              |              /
        SensorFrame: timestamp, 12 numbers, source name
                      |
                 Features        windows of 10 frames -> 48 numbers
                      |
                 Classifier      48 numbers -> letter + confidence
                      |
                 Assembler       stream of letters -> words
                      |
                  Speech         word -> audio through the Mac speakers
```

## The 12 channels

The channel layout is the planned glove's: 5 flex sensors, a 6-axis IMU and 1 contact sensor. It is a design intent, not a built device. None of these sensors was purchased. Each stand-in sensor fills the same 12 slots its own way.

| Index | Channel | Planned glove sensor | Synthetic sensor | Webcam stand-in |
|---|---|---|---|---|
| 0 to 4 | `flex_thumb` to `flex_pinky` | 5 flex sensors | hand-written shape per letter plus noise | sum of joint bend angles per finger |
| 5 to 7 | `accel_x`, `accel_y`, `accel_z` | IMU accelerometer | fixed per letter plus noise | image "down" direction relative to the hand |
| 8 to 10 | `gyro_x`, `gyro_y`, `gyro_z` | IMU gyroscope | rises during movement between letters | hand rotation between frames |
| 11 | `contact` | thumb contact switch | fixed per letter | thumb tip within 2.5 cm of the index finger |

The webcam values are estimates. A camera cannot sense gravity or rotation directly. See the docstring of `signtalk/sensors/camera.py`.

## Stages

Each stage takes and returns plain data: lists of numbers, strings and timestamps. No stage reaches into another stage's internals.

| Stage | File | Takes | Returns |
|---|---|---|---|
| Sensor contract | `signtalk/sensors/base.py` | nothing | defines `SensorFrame` and `SensorSource` |
| Synthetic sensor | `signtalk/sensors/synthetic.py` | letter sequence, random seed | `SensorFrame` stream, with labels for training |
| Webcam sensor | `signtalk/sensors/camera.py` | webcam images | `SensorFrame` stream, only when a hand is seen |
| Glove sensor | `signtalk/sensors/glove.py` | not written | |
| Features | `signtalk/features.py` | 10 consecutive frames | 48 numbers: mean, spread, minimum and maximum of each channel |
| Training | `signtalk/model/train.py`, `train_camera.py` | labelled recordings | a saved random forest of 100 decision trees |
| Classifier | `signtalk/model/classify.py` | 10 frames | one label and a confidence from 0 to 1 |
| Assembler | `signtalk/assembler.py` | label, confidence, timestamp | a committed letter or a finished word |
| Speech | `signtalk/speech.py` | text | audio through the macOS `say` command |

## The assembler's three settings

The classifier labels a new window every 5 frames: 10 times a second on synthetic data (50 frames per second) and 6 times a second on the webcam (30 frames per second). One held letter produces a run of identical labels. The assembler turns that run into one letter. Its settings are named constants at the top of `signtalk/assembler.py`:

| Setting | Value | What it does |
|---|---|---|
| `CONFIDENCE_FLOOR` | 0.6 | Predictions less confident than this count as "no letter". |
| `STABLE_PREDICTIONS` | 3 | A letter is committed after 3 agreeing predictions in a row, and only once however long it is held. |
| `WORD_TIMEOUT_SECONDS` | 1.0 | One second with no letter ends the word. |

## What has been shown about swapping sensors

- The same `features.py`, `classify.py` and `assembler.py` code ran on both stand-in sensors. Only the sensor file and the training data changed.
- The webcam model is loaded by the same `Classifier` class as the synthetic model.
- What does not carry over is the trained model. A model trained on one sensor does not work on another.
- The same holds within one sensor when the input format changes. The webcam model scored 0.199 on a public dataset (`docs/results/public_landmarks_eval.md`). The model was trained on MediaPipe's 3-D points; the public files store 2-D image points. Our own hand read in 2-D moved to within 0.03 to 0.04 of the public values, closing 80 percent of the gap (`docs/results/coordinate_comparison.txt`, letters A and B). Every source feeding the converter must use the same coordinate system as the training data.
- Whether the model works on other people's hands in a matching format has not been tested. A test with only A and B, trained once on 3-D points and once on 2-D points, scored 804 of 804 public samples both ways. A fist and an open hand are too different for that test to separate the formats, and the five-letter failure (public A read as TRANSITION) cannot occur without a TRANSITION class (`docs/results/two_letter_2d_test.txt`). The glove will need its own training data, and data from more than one person.
- `scripts/live_demo.py` runs webcam, features, classifier, assembler and speech, the same stages `scripts/demo.py` runs on synthetic data. The camera only produces a frame when a hand is visible, so the script also tells the assembler about images with no hand, which lets a word end when the hand drops. Replayed webcam recordings spelled every letter correctly (`docs/results/live_demo_replay.txt`). Three live runs committed 8 letters in 281.9 seconds, each spoken, with no word longer than one letter (`docs/results/live_demo_sessions.txt`).

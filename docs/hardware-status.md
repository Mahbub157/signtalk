# Hardware status

Written from what happened, including what failed. Last updated 2 December 2026.

## Glove: not built

| Item | Status |
|---|---|
| ESP32-S3 Sense board | Received from think[box] on 22 October 2026, delayed by shipping issues. Box opened, board connected to a computer. Flashed and tested on 4 December 2026, as reported by Mahbub Ahmed: a test program was loaded and ran. A sensor-reading test program is in `firmware/flash_test/`. |
| Basic Starter Kit for ESP32 | Received from think[box] on 22 October 2026, delayed by shipping. Flashed and tested on 4 December 2026, as reported by Mahbub Ahmed. |
| Seeed Studio XIAO Starter Kit | Received from think[box] on 22 October 2026, delayed by shipping. Flashed and tested on 4 December 2026, as reported by Mahbub Ahmed. |
| Flex sensors, IMU, contact switch | Never purchased. Planned only. |
| think[box] materials credit, $50 | Not received. |
| Firmware | Not written. The planned `firmware/` folder does not exist. |
| Glove sensor code (`signtalk/sensors/glove.py`) | Not written. |
| Data recorded from a glove | None. |

No sensor was bought, so none was wired. No reading has ever been taken from a glove. No code in this repository has run on glove hardware. The 12-channel layout in `docs/architecture.md` is a design intent, not a built device.

Causes:

- The laptop available during the semester was old. The development tools were tried on it and did not run properly. A replacement was bought late in the semester.
- There was no hardware team. The project restarted at Case Western this semester with one person, and attempts to find someone to help with the electronics did not succeed.

Background, as reported by Mahbub Ahmed: SignTalk began in 2025 in Bangladesh, where it reached a first prototype glove with a hardware team. Nothing from that prototype, hardware or data, is in this repository.

## Webcam stand-in: working

The MacBook webcam was used as a substitute sensor so that the classifier and speech could be tested on real human hands. It is not the glove.

| Step | What happened |
|---|---|
| Install MediaPipe | `pip install mediapipe` installed version 1.2.3 on Apple Silicon with Python 3.12 in 5 seconds, with no errors. |
| Hand tracking API | Version 1.2.3 no longer includes the older built-in hand tracker. Its replacement needs a separate model file, `hand_landmarker.task` (7.8 MB), downloaded from Google's MediaPipe storage. |
| Camera permission, first attempt | Failed. macOS refused camera access to the app running Python, and OpenCV reported "not authorized to capture video". |
| Camera permission, fix | Allowing Terminal in System Settings, Privacy and Security, Camera, then restarting Terminal. |
| First live run | 258 images in 10 seconds (26 per second). A hand was found in 103 of them (40 percent). The hand was moving in and out of view and making a fist. |
| Diagnostic, still open hand | Hand found in 299 of 299 images at 30 per second, at both detection settings tried (0.5 and 0.3). Brightness 136 of 255, hand 18 percent of the image. The earlier 40 percent came from movement, not lighting or framing. |
| Recording | 8 sessions, 3,882 frames, a hand found in every image (`docs/results/camera_sessions.txt`). |

Source for these figures: the docstring of `signtalk/sensors/camera.py`, and commits `29d67d5`, `5be6d97` and `25c9ee7`.

### Measured weaknesses of the webcam sensor

- Bend readings do not span 0 to 1. In the recordings, straight fingers in B read 0.19 to 0.32 on average, and the four fingers of the A fist read 0.90 to 1.00. In the first live run, a looser fist read only 0.72 to 0.80.
- A thumb folded across the palm reads only 0.45. Most of that fold happens at the base of the thumb, which the bend calculation only partly captures.
- Letter C reads close to B: a flat hand is 0.2 to 0.3 per finger, a C is 0.4 to 0.5.
- The rotation (gyroscope) values include tracking jitter, up to 7 radians per second.
- The contact channel read 0 in every frame of every letter session, including A, where the thumb rests beside the fist. It read 1 in 251 of 1,796 frames of movement between letters.
- MediaPipe labels the right hand as "Left". It expects a mirrored, selfie-style image, and our webcam images are not mirrored. It reported "Left" in all 599 frames of the two landmark sessions (`docs/results/coordinate_comparison.txt`). Bend values are unaffected because they are angles. The orientation channels in our recordings use flipped sideways axes as a result.
- The 12 channels are computed from 3-D points in meters. Read from 2-D image points instead, the same hand gives finger bend values 0.04 to 0.20 lower (`docs/results/coordinate_comparison.txt`). Data from another source must use the same format.

## Speech: working

The Mac's built-in `say` command speaks text with no internet connection and no API key. The project lead confirmed the speech is clearly audible on the MacBook speakers.

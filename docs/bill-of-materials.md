# Bill of materials

Last updated 2 December 2026. Funding: a $1,918 Sears think[box] Student Project Fund award.

## Hardware received

| Item | Quantity | Supplier | Cost | Status |
|---|---|---|---|---|
| ESP32-S3 Sense board | not recorded | not recorded | not recorded | Received. Never flashed successfully. |
| Starter kits | not recorded | not recorded | not recorded | Received. Contents not recorded. |

"Not recorded" means the figure is not in this repository yet. It should be filled in from purchase records.

## Hardware planned for the glove

These parts follow from the 12-channel layout in `docs/architecture.md`. Whether any were purchased is not recorded in this repository. None has been wired or tested.

| Part | Quantity | Channels | Purpose |
|---|---|---|---|
| Flex sensor | 5 | 0 to 4 | Bend of each finger |
| 6-axis IMU (3-axis accelerometer and 3-axis gyroscope) | 1 | 5 to 10 | Hand orientation and rotation |
| Contact switch | 1 | 11 | Thumb touching the index finger |
| ESP32-S3 Sense board | 1 | | Reads the sensors and sends readings over USB serial |

## Equipment used instead

| Item | Cost to project | Used for |
|---|---|---|
| MacBook Pro (Apple Silicon) built-in webcam | $0, existing | Stand-in sensor for the glove |
| MacBook Pro speakers | $0, existing | Speech output |

## Software

All free. Versions as installed in the project environment on 2 December 2026.

| Software | Version | Licence | Used for |
|---|---|---|---|
| Python | 3.12.16 | PSF | Everything |
| NumPy | 2.5.5 | BSD | Numbers and arrays |
| scikit-learn | 1.9.1 | BSD | Random forest classifier |
| SciPy | 1.18.1 | BSD | Hand rotation in the webcam sensor |
| MediaPipe | 1.2.3 | Apache 2.0 | Hand tracking from webcam images |
| MediaPipe hand landmarker model (`hand_landmarker.task`) | float16, latest as of 2 December 2026 | Apache 2.0 | Hand tracking model file, 7.8 MB |
| OpenCV (opencv-contrib-python) | 5.1.0.95 | Apache 2.0 | Webcam capture and preview window |
| macOS `say` | built into macOS | part of macOS | Speech |

## Data

| Dataset | Licence | Used for |
|---|---|---|
| Own webcam recordings, 8 sessions, 3,882 frames | own | Training and same-session testing |
| ASL Alphabet Hand Landmarks (Kaggle, borisgraudt, version 1) | CC0 1.0 | Testing only, never training |

"""Webcam sensor: a stand-in for the glove, built on MediaPipe hand tracking.

THE CAMERA IS NOT THE PRODUCT. SignTalk is a glove. No glove works yet, so
this module uses the MacBook webcam as a substitute sensor. Its only purpose
is to feed real human hand movement into the classification and speech
layers while the hardware does not exist.

How it works:
    MediaPipe finds 21 points on the hand in each webcam image, with 3-D
    positions in meters. This module turns those points into the same 12
    channels the planned glove would produce, so every later stage runs
    unchanged:

    index  channel      glove sensor          camera estimate
    -----  -----------  --------------------  ----------------------------------
    0-4    flex_*       five flex sensors     sum of joint bend angles per finger,
                                              scaled so 0 is straight, 1 is bent
    5-7    accel_x/y/z  IMU accelerometer     direction of "down" in the image,
                                              expressed relative to the hand
    8-10   gyro_x/y/z   IMU gyroscope         rotation of the hand since the last
                                              frame, in radians per second
    11     contact      thumb contact switch  1 if the thumb tip is within 2.5 cm
                                              of the index finger, else 0

    These are estimates. A camera cannot sense gravity or rotation directly.
    The accelerometer channels assume the webcam is upright, and the scaling
    constants below are first guesses. None of it has been compared with a
    real glove, because no glove data exists.

    The classifier trained on synthetic data will not recognise camera data
    well until it is retrained on camera recordings.

The hand landmark model file must be downloaded once (7.8 MB) to
data/models/hand_landmarker.task. See README.md.

Not verified:
    landmarks_to_vector() was checked on hand shapes typed in by hand: a flat
    hand gave flex 0.00 to 0.10, a fist gave 0.98, and a 30 degree turn over
    0.1 s gave 5.24 rad/s as expected.

    One 10-second live run on the MacBook webcam (scripts/camera_check.py,
    2 December 2026): 258 images at 26 per second, a hand found in 103 of
    them (40 percent), with a 4-second stretch where tracking lost the
    hand. Index to pinky flex read 0.26 to 0.45 with the hand open and 0.72
    to 0.80 in a fist, so the two are separable but the scaling is off:
    open does not reach 0 and a fist does not reach 1. Gyroscope readings
    reached 7 rad/s and include tracking jitter. The contact channel read 1
    during the fist. Accuracy on real signing has not been measured.

    The 40 percent in that run came from the hand moving in and out of view
    and making a fist, not from the setup. scripts/camera_diagnostic.py,
    run the same day with one open hand held still: hand found in 299 of
    299 images (100 percent) at 30 per second, at both confidence 0.5 and
    0.3. Brightness 136 of 255, sharpness 144, hand 18 percent of the
    image, no backlighting. Fists and fast movement remain the likely
    cause of missed frames.

    macOS camera permission: the app that runs Python (for example
    Terminal) must be allowed in System Settings > Privacy & Security >
    Camera, and then restarted.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator

import numpy as np
from scipy.spatial.transform import Rotation

from signtalk.sensors.base import SensorFrame, SensorSource

DEFAULT_LANDMARKER_PATH = Path("data/models/hand_landmarker.task")

# MediaPipe hand point numbers. 0 is the wrist. Each finger has four points
# from knuckle to tip.
WRIST = 0
FINGER_POINTS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 5, 9, 17
THUMB_TIP = 4
INDEX_SIDE_POINTS = (5, 6, 7, 8)

# Total bend angle (radians) treated as a fully bent finger, flex = 1.0.
# First guesses, not calibrated against anyone's hand.
FULL_BEND_RADIANS = {"thumb": 1.6, "index": 4.0, "middle": 4.0, "ring": 4.0, "pinky": 4.0}

# Thumb tip closer than this to the index finger counts as contact.
CONTACT_DISTANCE_METERS = 0.025

# Image "down" direction in MediaPipe world coordinates (y points down).
GRAVITY_IN_CAMERA = np.array([0.0, 1.0, 0.0])


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    """Angle in radians between two direction vectors."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)))


def finger_flex(points: np.ndarray) -> list[float]:
    """Bend of each finger from 0 (straight) to 1 (fully bent).

    Adds up the angle at each joint between one bone and the next.
    """
    flex = []
    for name, chain in FINGER_POINTS.items():
        start = (WRIST,) + chain if name != "thumb" else chain
        bones = [points[start[i + 1]] - points[start[i]] for i in range(len(start) - 1)]
        total = sum(_angle(bones[i], bones[i + 1]) for i in range(len(bones) - 1))
        flex.append(min(1.0, total / FULL_BEND_RADIANS[name]))
    return flex


def hand_rotation(points: np.ndarray, is_left: bool) -> np.ndarray:
    """3x3 matrix whose columns are the hand's own axes, in camera coordinates.

    y: wrist toward the middle knuckle (along the fingers).
    x: across the knuckles, from pinky side to index side, made square to y.
    z: out of the palm (x cross y).
    A left hand is mirrored so both hands use the same convention.
    """
    y = points[MIDDLE_MCP] - points[WRIST]
    y /= np.linalg.norm(y) or 1.0
    x = points[INDEX_MCP] - points[PINKY_MCP]
    x -= np.dot(x, y) * y
    x /= np.linalg.norm(x) or 1.0
    if is_left:
        x = -x
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def landmarks_to_vector(
    points: np.ndarray,
    is_left: bool,
    previous_rotation: np.ndarray | None,
    dt: float,
) -> tuple[list[float], np.ndarray]:
    """Turn 21 hand points (meters) into the 12 glove-shaped channels.

    Returns the 12 values and this frame's hand rotation, which the caller
    passes back in as previous_rotation for the next frame.
    """
    points = np.asarray(points, dtype=float)
    if points.shape != (21, 3):
        raise ValueError("Expected 21 points with x, y, z each")

    flex = finger_flex(points)
    rotation = hand_rotation(points, is_left)
    accel = (rotation.T @ GRAVITY_IN_CAMERA).tolist()

    if previous_rotation is None or dt <= 0:
        gyro = [0.0, 0.0, 0.0]
    else:
        # Rotation from last frame to this one, in the hand's own axes.
        delta = Rotation.from_matrix(previous_rotation.T @ rotation)
        gyro = (delta.as_rotvec() / dt).tolist()

    thumb_tip = points[THUMB_TIP]
    nearest = min(np.linalg.norm(thumb_tip - points[i]) for i in INDEX_SIDE_POINTS)
    contact = 1.0 if nearest < CONTACT_DISTANCE_METERS else 0.0

    return flex + accel + gyro + [contact], rotation


class CameraSource(SensorSource):
    """Reads the webcam and yields glove-shaped 12-channel frames.

    A stand-in for the glove. See the module docstring.

    A frame is yielded only when a hand is found. When no hand is in view,
    nothing is yielded, the same as a glove that is switched off.

    Args:
        camera_index: Which camera to open. 0 is the built-in webcam.
        landmarker_path: Where the MediaPipe hand model file is.
        on_image: Optional function called with each camera image and the
            hand points (or None). Used to show a preview window.
        min_confidence: How sure MediaPipe must be, from 0 to 1, before it
            reports a hand and keeps tracking it. MediaPipe's default is 0.5.
            Lower values find more hands and more false ones.

    After each yielded frame, `last_landmarks` holds the raw hand points
    behind it: "world" (3-D, meters, what the 12 channels are computed from),
    "image" (x and y as a share of image width and height, z relative depth,
    the format most public datasets store) and "is_left". Used to compare the
    two coordinate systems on the same frames.
    """

    name = "camera"
    channel_count = 12

    def __init__(
        self,
        camera_index: int = 0,
        landmarker_path: str | Path = DEFAULT_LANDMARKER_PATH,
        on_image=None,
        min_confidence: float = 0.5,
    ) -> None:
        self.camera_index = camera_index
        self.landmarker_path = Path(landmarker_path)
        self.on_image = on_image
        self.min_confidence = min_confidence
        self.last_landmarks: dict | None = None
        if not self.landmarker_path.exists():
            raise FileNotFoundError(
                f"Hand model not found at {self.landmarker_path}. Download it with:\n"
                "  curl -L -o data/models/hand_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                "hand_landmarker/float16/latest/hand_landmarker.task"
            )

    def frames(self) -> Iterator[SensorFrame]:
        # Imported here so the rest of SignTalk works without MediaPipe installed.
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        capture = cv2.VideoCapture(self.camera_index)
        if not capture.isOpened():
            raise RuntimeError(
                "Could not open the webcam. On macOS, allow camera access for the app "
                "running Python (System Settings > Privacy & Security > Camera)."
            )
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.landmarker_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=self.min_confidence,
            min_hand_presence_confidence=self.min_confidence,
            min_tracking_confidence=self.min_confidence,
        )
        landmarker = vision.HandLandmarker.create_from_options(options)
        start = time.monotonic()
        previous_rotation, previous_time = None, None

        try:
            while True:
                ok, image_bgr = capture.read()
                if not ok:
                    raise RuntimeError("The webcam stopped returning images.")
                now = time.monotonic() - start
                rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(now * 1000)
                )

                if not result.hand_world_landmarks:
                    previous_rotation, previous_time = None, None
                    if self.on_image:
                        self.on_image(image_bgr, None)
                    continue

                world = np.array([[p.x, p.y, p.z] for p in result.hand_world_landmarks[0]])
                is_left = result.handedness[0][0].category_name == "Left"
                dt = now - previous_time if previous_time is not None else 0.0
                vector, previous_rotation = landmarks_to_vector(world, is_left, previous_rotation, dt)
                self.last_landmarks = {
                    "world": world,
                    "image": np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]]),
                    "is_left": is_left,
                }
                previous_time = now
                if self.on_image:
                    self.on_image(image_bgr, result.hand_landmarks[0])
                yield SensorFrame(now, tuple(vector), self.name)
        finally:
            landmarker.close()
            capture.release()

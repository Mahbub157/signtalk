"""Synthetic gesture data shaped like the planned glove.

No real glove data exists. The glove was never wired or flashed, so this
module invents readings that have the same shape the glove is planned to
produce. It is the only working sensor source today. Its purpose is to let
the feature, model, assembler and speech layers be built and tested before
any hardware works. Accuracy on this data says nothing about accuracy on a
real glove.

Channel mapping (12 channels, matching the planned glove):

    index  channel         planned sensor            units / range
    -----  --------------  ------------------------  ----------------------
    0      flex_thumb      flex sensor, thumb        0.0 straight, 1.0 bent
    1      flex_index      flex sensor, index        0.0 straight, 1.0 bent
    2      flex_middle     flex sensor, middle       0.0 straight, 1.0 bent
    3      flex_ring       flex sensor, ring         0.0 straight, 1.0 bent
    4      flex_pinky      flex sensor, pinky        0.0 straight, 1.0 bent
    5      accel_x         IMU accelerometer         g
    6      accel_y         IMU accelerometer         g
    7      accel_z         IMU accelerometer         g
    8      gyro_x          IMU gyroscope             rad/s
    9      gyro_y          IMU gyroscope             rad/s
    10     gyro_z          IMU gyroscope             rad/s
    11     contact         thumb tip contact switch  0.0 open, 1.0 closed

Five flex sensors, plus a six-axis IMU (three accelerometer and three
gyroscope axes), plus one contact sensor, gives twelve channels.

How the data is made:
    Each letter has a hand-written "prototype" vector (what an ideal reading
    might look like). The source holds a letter for a while, then blends
    smoothly to the next letter using an ease-in-out curve, so values glide
    rather than jump. While the hand is moving between letters the gyroscope
    channels show motion. Every channel gets its own amount of random noise.
    The prototypes are educated guesses about hand shape, not measurements.
"""

from __future__ import annotations

import math
import random
import time
from typing import Iterator

from signtalk.sensors.base import SensorFrame, SensorSource

CHANNEL_NAMES: tuple[str, ...] = (
    "flex_thumb",
    "flex_index",
    "flex_middle",
    "flex_ring",
    "flex_pinky",
    "accel_x",
    "accel_y",
    "accel_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
    "contact",
)

# Label used for frames recorded while the hand moves between two letters.
TRANSITION_LABEL = "TRANSITION"

# Ideal readings for five static ASL letters. Gyro channels are zero because a
# held letter does not rotate. Accelerometer values describe where gravity
# points relative to the back of the hand (palm facing forward, fingers up).
#            thumb index middle ring pinky  ax    ay    az   gx  gy  gz  contact
PROTOTYPES: dict[str, tuple[float, ...]] = {
    # A: fist, thumb straight up along the side of the index finger.
    "A": (0.20, 0.95, 0.95, 0.95, 0.95, 0.00, -0.95, 0.30, 0.0, 0.0, 0.0, 1.0),
    # B: four fingers straight and together, thumb folded across the palm.
    "B": (0.85, 0.05, 0.05, 0.05, 0.05, 0.00, -1.00, 0.05, 0.0, 0.0, 0.0, 0.0),
    # C: all fingers curved into a C shape, hand turned to the side.
    "C": (0.45, 0.50, 0.50, 0.50, 0.50, 0.70, -0.70, 0.10, 0.0, 0.0, 0.0, 0.0),
    # L: thumb and index straight in an L, other fingers bent.
    "L": (0.05, 0.05, 0.95, 0.95, 0.95, 0.00, -0.95, 0.25, 0.0, 0.0, 0.0, 0.0),
    # Y: thumb and pinky straight, middle three fingers bent.
    "Y": (0.05, 0.95, 0.95, 0.95, 0.05, 0.10, -0.90, 0.30, 0.0, 0.0, 0.0, 0.0),
}

# Standard deviation of random noise added to each channel.
# Flex sensors are noisy, accelerometers less so, gyros a little, contact none
# (a switch is either open or closed).
NOISE_STD: tuple[float, ...] = (
    0.03, 0.03, 0.03, 0.03, 0.03,  # flex
    0.02, 0.02, 0.02,              # accelerometer
    0.05, 0.05, 0.05,              # gyroscope
    0.00,                          # contact
)

# How much the gyroscope reacts to the hand moving between letters.
GYRO_GAIN = 2.0


def _ease_in_out(t: float) -> float:
    """Map 0..1 to 0..1 along a smooth S-curve (slow start, slow finish)."""
    return 0.5 - 0.5 * math.cos(math.pi * t)


class SyntheticSource(SensorSource):
    """Generates labelled 12-channel gesture frames for five ASL letters.

    This is invented data, not sensor data. See the module docstring.

    Args:
        letters: Which letters to cycle through. Defaults to all five.
        sample_rate_hz: Frames per second of simulated time.
        hold_seconds: How long each letter is held.
        transition_seconds: How long the blend between two letters takes.
        seed: Random seed, so the same seed gives the same data every run.
        realtime: If True, wait between frames so they arrive at
            sample_rate_hz in real time (useful for a live demo). If False,
            frames are produced as fast as possible (useful for training).
    """

    name = "synthetic"
    channel_count = len(CHANNEL_NAMES)

    def __init__(
        self,
        letters: tuple[str, ...] | None = None,
        sample_rate_hz: float = 50.0,
        hold_seconds: float = 0.6,
        transition_seconds: float = 0.2,
        seed: int | None = 0,
        realtime: bool = False,
    ) -> None:
        self.letters = tuple(letters) if letters else tuple(PROTOTYPES)
        unknown = [l for l in self.letters if l not in PROTOTYPES]
        if unknown:
            raise ValueError(f"No prototype for letters: {unknown}")
        if len(self.letters) < 2:
            raise ValueError("Need at least two letters to move between")
        self.sample_rate_hz = sample_rate_hz
        self.hold_frames = max(1, round(hold_seconds * sample_rate_hz))
        self.transition_frames = max(1, round(transition_seconds * sample_rate_hz))
        self.realtime = realtime
        self._rng = random.Random(seed)

    def labelled_frames(self) -> Iterator[tuple[SensorFrame, str]]:
        """Yield (frame, label) pairs forever.

        The label is the letter being held, or TRANSITION_LABEL while the
        hand moves between two letters. Labels exist only because the data is
        synthetic. A real sensor will not know what letter is being signed.
        """
        yield from self._run(self._random_letters(), start_time=0.0)

    def scripted_labelled_frames(
        self, letters: str | list[str], start_time: float = 0.0
    ) -> Iterator[tuple[SensorFrame, str]]:
        """Yield (frame, label) pairs that sign `letters` in order, then stop.

        Each letter is held, then blended into the next, the same way as
        labelled_frames(). Used to feed a known spelling through the pipeline.
        Timestamps start at `start_time` seconds.
        """
        letters = list(letters)
        unknown = [l for l in letters if l not in PROTOTYPES]
        if unknown:
            raise ValueError(f"No prototype for letters: {unknown}")
        if not letters:
            return
        yield from self._run(iter(letters), start_time=start_time)

    def _random_letters(self) -> Iterator[str]:
        """Endless random letters, never the same letter twice in a row."""
        current = self._rng.choice(self.letters)
        while True:
            yield current
            current = self._rng.choice([l for l in self.letters if l != current])

    def _run(
        self, letters: Iterator[str], start_time: float
    ) -> Iterator[tuple[SensorFrame, str]]:
        """Hold each letter from `letters`, blending smoothly into the next."""
        dt = 1.0 / self.sample_rate_hz
        index = 0
        current = next(letters)

        while True:
            # Hold the current letter.
            for _ in range(self.hold_frames):
                yield self._emit(start_time + index * dt, PROTOTYPES[current], 0.0, current)
                index += 1

            # Blend toward the next letter, or stop if there is none.
            nxt = next(letters, None)
            if nxt is None:
                return
            start, end = PROTOTYPES[current], PROTOTYPES[nxt]
            for step in range(1, self.transition_frames + 1):
                t = step / (self.transition_frames + 1)
                w = _ease_in_out(t)
                blended = tuple(a + (b - a) * w for a, b in zip(start, end))
                # Rate of change of the blend weight. Peaks mid-transition,
                # which is when a real hand would be rotating fastest.
                speed = math.sin(math.pi * t)
                yield self._emit(start_time + index * dt, blended, speed, TRANSITION_LABEL)
                index += 1
            current = nxt

    def frames(self) -> Iterator[SensorFrame]:
        """Yield frames without labels, as a real sensor would."""
        for frame, _label in self.labelled_frames():
            yield frame

    def _emit(
        self,
        timestamp: float,
        base: tuple[float, ...],
        motion: float,
        label: str,
    ) -> tuple[SensorFrame, str]:
        values = []
        for ch, (value, std) in enumerate(zip(base, NOISE_STD)):
            if 8 <= ch <= 10:
                # Gyro: motion signal in a direction that differs per axis,
                # so transitions do not all look identical.
                value += GYRO_GAIN * motion * (1.0, -0.6, 0.4)[ch - 8]
            value += self._rng.gauss(0.0, std) if std else 0.0
            if ch <= 4:
                value = min(1.0, max(0.0, value))  # flex sensors cannot leave 0..1
            elif ch == 11:
                value = 1.0 if value >= 0.5 else 0.0  # contact is a switch
            values.append(value)

        if self.realtime:
            time.sleep(1.0 / self.sample_rate_hz)

        return SensorFrame(timestamp, tuple(values), self.name), label

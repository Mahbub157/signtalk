"""The shared contract between every sensor and the rest of the pipeline.

The classifier never knows which sensor it is reading. Each sensor (synthetic
data, the webcam stand-in, the planned glove) turns its raw signal into
SensorFrame objects, and everything downstream only ever sees SensorFrame.
This is what lets the pipeline move from synthetic data to glove hardware
without rewriting the model, the assembler or the speech layer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class SensorFrame:
    """One reading from one sensor at one moment.

    Attributes:
        timestamp: Time of the reading in seconds.
        vector: The reading itself, one float per channel. Stored as a tuple
            so a frame cannot be changed after it is created.
        source_name: Which sensor produced the frame, for example "synthetic".
            Used for logging only. The classifier must not read it.
    """

    timestamp: float
    vector: tuple[float, ...]
    source_name: str

    def __post_init__(self) -> None:
        # Accept any sequence of numbers (list, tuple) and store it as a tuple
        # of floats, so every source produces the same plain shape.
        object.__setattr__(self, "vector", tuple(float(v) for v in self.vector))
        if not self.vector:
            raise ValueError("SensorFrame.vector must have at least one channel")


class SensorSource(ABC):
    """Anything that produces SensorFrame objects.

    A subclass sets `name` and `channel_count` and implements `frames()`.
    """

    name: str = "unnamed"
    channel_count: int = 0

    @abstractmethod
    def frames(self) -> Iterator[SensorFrame]:
        """Yield frames one at a time, in time order.

        A source may be endless. Callers that want a fixed number of frames
        should use itertools.islice.
        """
        raise NotImplementedError

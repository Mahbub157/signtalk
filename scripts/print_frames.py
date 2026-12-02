"""Print ten synthetic frames with their labels, to show the sensor layer runs.

Run from the repository root:

    .venv/bin/python scripts/print_frames.py

The data is synthetic. No glove exists yet. By default the script prints
every 8th frame so the ten lines span more than one letter and show a
transition. Use --step 1 to see ten consecutive frames.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

# Make the signtalk package importable when this file is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signtalk.sensors.synthetic import CHANNEL_NAMES, SyntheticSource  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=10, help="frames to print")
    parser.add_argument("--step", type=int, default=8, help="print every Nth frame")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    args = parser.parse_args()

    source = SyntheticSource(seed=args.seed)
    print(f"source={source.name}  channels={source.channel_count}  "
          f"rate={source.sample_rate_hz:g} Hz  (synthetic data, not a glove)")
    short = [n.replace("flex_", "f_").replace("accel_", "a").replace("gyro_", "g")
             for n in CHANNEL_NAMES]
    print(f"{'time':>6}  {'label':<10}  " + " ".join(f"{s:>7}" for s in short))

    picked = itertools.islice(source.labelled_frames(), 0, args.count * args.step, args.step)
    for frame, label in picked:
        values = " ".join(f"{v:7.2f}" for v in frame.vector)
        print(f"{frame.timestamp:6.2f}  {label:<10}  {values}")


if __name__ == "__main__":
    main()

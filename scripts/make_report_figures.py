"""Draw the figures used in report/signtalk-final-report.html.

Every figure is drawn from a file in this repository:

    hands.svg      hand points from data/camera_landmarks/ (this project's
                   webcam recordings of A and B) and from the public test set
                   in data/external/asl_alphabet_hand_landmarks/ (C, L, Y and
                   the public A and B).
    live_runs.svg  the three live runs in docs/results/live_demo_sessions.txt.
    results.svg    the scores in docs/results/ (paths are listed in the chart).
    demo_still.png one frame of demo.mov (the synthetic demo), if demo.mov is
                   present in the project root. demo.mov is not committed.

The webcam is a stand-in for the glove. No figure shows glove data, because
no glove was built.

Run from the repository root:

    .venv/bin/python scripts/make_report_figures.py
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

OUT = Path("report/figures")
INK, MUTED, RULE, ACCENT = "#1c1c1c", "#6b6b6b", "#cfcfcf", "#a8462c"
FONT = 'font-family="Helvetica Neue, Helvetica, Arial, sans-serif"'

# MediaPipe's 21 hand points, joined finger by finger.
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
         (17, 18), (18, 19), (19, 20)]


def svg(width: int, height: int, body: list[str], label: str) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="100%" role="img" aria-label="{label}" {FONT}>\n' + "\n".join(body) + "\n</svg>\n")


def draw_hand(points: np.ndarray, x: float, y: float, size: float, colour: str) -> list[str]:
    """Fit 21 (x, y) image points into a size-by-size square at (x, y)."""
    p = points[:, :2].copy()
    lo, hi = p.min(axis=0), p.max(axis=0)
    scale = (size * 0.86) / max(hi - lo)
    centre = (lo + hi) / 2
    p = (p - centre) * scale + np.array([x + size / 2, y + size / 2])
    out = [f'<line x1="{p[a, 0]:.1f}" y1="{p[a, 1]:.1f}" x2="{p[b, 0]:.1f}" y2="{p[b, 1]:.1f}" '
           f'stroke="{colour}" stroke-width="1.6" stroke-linecap="round"/>' for a, b in BONES]
    out += [f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{2.6 if i in (4, 8, 12, 16, 20) else 1.8}" '
            f'fill="{colour}"/>' for i, (px, py) in enumerate(p)]
    return out


def typical_public_sample(letter: str) -> np.ndarray:
    """The public sample closest to the average shape of its letter."""
    files = sorted(Path(f"data/external/asl_alphabet_hand_landmarks/landmarks/{letter}").glob("*.npy"))
    hands = np.stack([np.load(f, allow_pickle=False).astype(float).reshape(21, 3)[:, :2] for f in files])
    norm = hands - hands[:, :1]
    norm /= np.linalg.norm(norm[:, 9], axis=1)[:, None, None]
    mean = norm.mean(axis=0)
    return hands[int(np.argmin(((norm - mean) ** 2).sum(axis=(1, 2))))]


def hands_figure() -> str:
    letters = ["A", "B", "C", "L", "Y"]
    left, cell, gap, top = 150, 88, 10, 26
    body = []
    for i, letter in enumerate(letters):
        cx = left + i * (cell + gap) + cell / 2
        body.append(f'<text x="{cx}" y="14" text-anchor="middle" font-size="12" font-weight="600" fill="{INK}">{letter}</text>')
    rows = [("This project's webcam", "recording, one person", INK),
            ("Public test set", "other people", MUTED)]
    for r, (title, sub, colour) in enumerate(rows):
        y = top + r * (cell + gap)
        body.append(f'<text x="0" y="{y + cell / 2 - 3}" font-size="10.5" font-weight="600" fill="{INK}">{title}</text>')
        body.append(f'<text x="0" y="{y + cell / 2 + 11}" font-size="9.5" fill="{MUTED}">{sub}</text>')
        for i, letter in enumerate(letters):
            x = left + i * (cell + gap)
            body.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="none" stroke="{RULE}" stroke-width="0.75"/>')
            if r == 0:
                files = sorted(Path(f"data/camera_landmarks/{letter}").glob("*.landmarks.npz"))
                if not files:
                    body.append(f'<text x="{x + cell / 2}" y="{y + cell / 2 - 2}" text-anchor="middle" font-size="8.5" fill="{MUTED}">points not saved,</text>')
                    body.append(f'<text x="{x + cell / 2}" y="{y + cell / 2 + 10}" text-anchor="middle" font-size="8.5" fill="{MUTED}">bend values only</text>')
                    continue
                image = np.load(files[0])["image"]
                points = image[len(image) // 2].copy()
                # x and y are shares of image width and height. The image size was not
                # saved; MacBook webcams give 16:9 images, so x is stretched by 16/9.
                points[:, 0] *= 16 / 9
            else:
                points = typical_public_sample(letter)
            body += draw_hand(points, x, y, cell, colour)
    height = top + 2 * cell + gap + 2
    return svg(left + 5 * cell + 4 * gap + 2, height, body, "Hand points for letters A, B, C, L and Y")


def live_runs_figure() -> str:
    text = Path("docs/results/live_demo_sessions.txt").read_text()
    runs = re.split(r"^--- Run \d+$", text, flags=re.M)[1:]
    runs[-1] = runs[-1].split("--- Totals")[0]
    left, width, lane, top, max_t = 64, 560, 46, 18, 140.0
    sx = lambda t: left + t / max_t * width  # noqa: E731
    body = []
    for t in range(0, 141, 20):
        body.append(f'<line x1="{sx(t):.1f}" y1="{top - 6}" x2="{sx(t):.1f}" y2="{top + 3 * lane - 8}" stroke="{RULE}" stroke-width="0.5"/>')
        body.append(f'<text x="{sx(t):.1f}" y="{top + 3 * lane + 6}" text-anchor="middle" font-size="9" fill="{MUTED}">{t} s</text>')
    for r, run in enumerate(runs):
        y = top + r * lane + 18
        end = float(re.search(r"in ([\d.]+) s", run).group(1))
        body.append(f'<text x="0" y="{y + 4}" font-size="10.5" font-weight="600" fill="{INK}">Run {r + 1}</text>')
        body.append(f'<line x1="{left}" y1="{y}" x2="{sx(end):.1f}" y2="{y}" stroke="{INK}" stroke-width="1.2"/>')
        body.append(f'<line x1="{sx(end):.1f}" y1="{y - 5}" x2="{sx(end):.1f}" y2="{y + 5}" stroke="{INK}" stroke-width="1.2"/>')
        for t, letter in re.findall(r"^\s*([\d.]+)s\s+letter (\w)", run, flags=re.M):
            x = sx(float(t))
            body.append(f'<circle cx="{x:.1f}" cy="{y}" r="8" fill="{ACCENT}"/>')
            body.append(f'<text x="{x:.1f}" y="{y + 3.6}" text-anchor="middle" font-size="10" font-weight="600" fill="#ffffff">{letter}</text>')
    return svg(left + width + 12, top + 3 * lane + 10, body, "Letters committed and spoken during three live webcam runs")


def results_figure() -> str:
    rows = [
        ("Classifier, invented data", 0.871, "0.871 on 599 windows", "synthetic_training.txt", None),
        ("Classifier, webcam, same recordings", 0.988, "0.988 on 84 windows, optimistic", "camera_same_session.txt", None),
        ("Classifier, other people (public data)", 0.199, "0.199 on 2,015 samples", "public_landmarks_eval.md", 0.20),
        ("Full pipeline, replayed webcam frames", 1.0, "13 of 13 letters", "live_demo_replay.txt", None),
    ]
    left, width, row_h, top = 230, 300, 34, 8
    body = []
    for i, (name, value, label, src, chance) in enumerate(rows):
        y = top + i * row_h
        body.append(f'<text x="0" y="{y + 12}" font-size="10.5" fill="{INK}">{name}</text>')
        body.append(f'<text x="0" y="{y + 25}" font-size="8" fill="{MUTED}">{src}</text>')
        body.append(f'<rect x="{left}" y="{y + 3}" width="{width}" height="14" fill="#efefef"/>')
        colour = ACCENT if chance else INK
        body.append(f'<rect x="{left}" y="{y + 3}" width="{value * width:.1f}" height="14" fill="{colour}"/>')
        body.append(f'<text x="{left}" y="{y + 29}" font-size="9" fill="{MUTED}">{label}</text>')
        if chance:
            cx = left + chance * width
            body.append(f'<line x1="{cx:.1f}" y1="{y}" x2="{cx:.1f}" y2="{y + 20}" stroke="{INK}" stroke-width="1" stroke-dasharray="2 2"/>')
            body.append(f'<text x="{cx + 4:.1f}" y="{y + 14}" font-size="9" fill="{INK}">chance, 0.20</text>')
    for v in (0, 0.5, 1):
        x = left + v * width
        body.append(f'<text x="{x:.1f}" y="{top + 4 * row_h + 8}" text-anchor="middle" font-size="9" fill="{MUTED}">{v:g}</text>')
    return svg(left + width + 10, top + 4 * row_h + 12, body, "Accuracy of each test, from 0 to 1")


def demo_still() -> bool:
    movie = Path("demo.mov")
    if not movie.exists() or not shutil.which("ffmpeg"):
        return False
    # Frame at 20.5 s shows all three words. The window title bar (top 62 px) is cropped off.
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", "20.5", "-i", str(movie), "-frames:v", "1",
                    "-vf", "crop=1160:520:0:62", str(OUT / "demo_still.png")], check=True)
    return True


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hands.svg").write_text(hands_figure())
    (OUT / "live_runs.svg").write_text(live_runs_figure())
    (OUT / "results.svg").write_text(results_figure())
    still = demo_still()
    print(f"Wrote hands.svg, live_runs.svg, results.svg{', demo_still.png' if still else ''} to {OUT}/")


if __name__ == "__main__":
    main()

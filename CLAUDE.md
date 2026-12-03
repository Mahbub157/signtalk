# SignTalk

Sign-language gesture to speech. An embedded AI wearable that reads hand gestures and speaks them aloud, so a Deaf or non-verbal signer can be understood by someone who does not sign.

This repository is the **software layer only**. See "Hard constraints" before writing any code.

---

## Who is working here

Mahbub Ahmed, MS Business Analytics and Intelligence, Case Western Reserve University. Not a professional software engineer. Builds by directing AI tools rather than writing code line by line.

What that means for you:
- Explain what a file does and why, in plain language, before or after writing it.
- Never leave a step as "configure X" without the exact commands.
- When giving terminal steps, always give the complete block: `cd` into the project, install, run, then `git add`, `git commit`, `git push`. Never a fragment.
- Prefer boring, well-documented libraries over clever ones.
- If something cannot work on this machine, say so immediately rather than writing code that will fail.

Writing style for anything human-readable (README, docstrings, report text): no em dashes, no "leverage", no "seamless", no "robust solution". Plain declarative sentences.

---

## Hard constraints

Read these before proposing anything.

**1. There is no working hardware.**
The ESP32-S3 Sense board and starter kits were received but never wired to sensors and never flashed. There has been no hardware team at Case Western; an earlier 2025 prototype built in Bangladesh is not part of this repository. No sensor data has ever been captured from a real glove. Nothing in this repository has been verified on hardware.

**2. Never claim hardware verification.**
Any firmware in this repo is unverified. Any README, comment, commit message or report text must say so plainly. Do not write "tested on device", "working prototype" or similar. If a function has never run against real sensors, its docstring says so.

**3. The camera is a stand-in, not the product.**
Where a live demo uses the MacBook webcam, that is a substitute sensor for validating the classification and speech layers. It is not the glove. Say this everywhere it appears.

**4. Timeline.**
The think[box] Embedded AI Microgrant final report is due December 4, 2026, 11:59 PM. Work in that order of priority: something that runs, then something that is documented, then something that is elegant.

---

## Architecture

The central design decision: **the classifier never knows which sensor it is reading.**

```
┌──────────────┐
│ SensorSource │  abstract: yields SensorFrame
└──────┬───────┘
       │
   ┌───┴────┬──────────────┐
   │        │              │
Camera   Glove        Synthetic
(works)  (stub)       (works)
   │        │              │
   └───┬────┴──────────────┘
       │  SensorFrame: (timestamp, vector[N], source_name)
       ▼
┌──────────────┐
│  Featurizer  │  windowing, normalization
└──────┬───────┘
       ▼
┌──────────────┐
│  Classifier  │  gesture vector → label + confidence
└──────┬───────┘
       ▼
┌──────────────┐
│   Assembler  │  labels → words, debounce, hold-to-commit
└──────┬───────┘
       ▼
┌──────────────┐
│    Speech    │  text → audio out
└──────────────┘
```

Every stage takes and returns plain data structures. No stage imports another stage's internals.

Why this matters and why it goes in the report: the glove and the camera produce different raw signals but the same shape of problem. Building to the `SensorFrame` interface means the pipeline built and validated this semester drops onto glove hardware without rewriting the model, the assembler or the speech layer. That is the real deliverable.

### Directory layout

```
signtalk/
├── CLAUDE.md
├── README.md
├── requirements.txt
├── signtalk/
│   ├── sensors/
│   │   ├── base.py          SensorSource, SensorFrame
│   │   ├── synthetic.py     generates labelled gesture data
│   │   ├── camera.py        MediaPipe hand landmarks
│   │   └── glove.py         ESP32 serial reader (UNVERIFIED)
│   ├── features.py
│   ├── model/
│   │   ├── train.py
│   │   └── classify.py
│   ├── assembler.py
│   └── speech.py
├── firmware/
│   └── signtalk_esp32/      Arduino sketch (UNVERIFIED, DOES NOT COMPILE-CHECKED)
├── scripts/
│   ├── collect.py           record a session to disk
│   └── demo.py              end to end runnable demo
├── data/                    gitignored except schema docs
└── docs/
    ├── architecture.md
    ├── hardware-status.md   what was received, what was attempted, what failed
    └── bill-of-materials.md
```

---

## Environment

macOS, Apple Silicon (arm64). Python 3.12 in a virtual environment at `.venv`.

Speech output uses the macOS built-in `say` command via `subprocess`. No TTS library, no API key, no network. It always works and it is one line.

**MediaPipe is the one risky dependency.** If `pip install mediapipe` fails on arm64, do not spend more than fifteen minutes on it. Fall back to the synthetic sensor for the demo and note the failure in `docs/hardware-status.md`. The synthetic path is sufficient for a submittable deliverable.

---

## Build order

Do these in sequence. Each one must run before starting the next.

1. `sensors/base.py` and `sensors/synthetic.py`. Prove a frame can be produced.
2. `speech.py`. Prove the Mac speaks a string.
3. `features.py` and `model/train.py`. Train on synthetic data, print accuracy.
4. `model/classify.py` and `assembler.py`. Labels become words.
5. `scripts/demo.py`. Synthetic source end to end, speaking output.
6. `sensors/camera.py`. Only now, and only if MediaPipe installed.
7. `firmware/`. Last. It is documentation of intent, not a working artifact.
8. `docs/`. Written from what actually happened, including what failed.

Stop and tell Mahbub after each step rather than running the whole sequence silently.

---

## Rules for commits

Small commits, one per build step above. Commit message says what changed and what is still unverified. Example:

```
Add synthetic sensor source and SensorFrame interface

Generates labelled 12-channel gesture vectors for five ASL letters.
No real sensor data exists yet; this is the only working source.
```

---

## What this project is for beyond the grant

SignTalk was entered in Venture4Impact 2026 and holds a $1,918 Sears think[box] Student Project Fund award with an interim report due January 29, 2027. It is a candidate for the MPSC Social Impact track and the Fundación Mapfre social inclusion category. Code written here will be read by non-engineers evaluating a venture, so the README matters as much as the pipeline.

---

## Git automation

- The git repository root is `/Volumes/Workspace/signtalk`, the same folder as this file. Run every git and gh command from there.
- After each completed build step, without being asked, run `git add -A`, commit with a message that says what changed and what is still unverified, then `git push`.
- On the first push, create the remote with `gh repo create signtalk --public --source=. --remote=origin --push`.
- Never force push. Never rewrite history (no `--amend` on pushed commits, no rebase, no `reset --hard`).
- If a push fails, report the error to Mahbub rather than working around it.
- Use `.venv/bin/python` (at the repository root) for everything. Never use the system Python.

---

## Writing standards

These rules apply to README.md, every docstring, and everything in `docs/`.

**Banned:**
- Em dashes.
- Emoji.
- The words "leverage", "seamless", "robust", "cutting-edge", "empower", "revolutionize", "state-of-the-art", "unlock" and "harness".
- Any sentence that opens with "In today's world" or a similar scene-setting phrase.
- Lists of three adjectives.

**Required:**
- Short declarative sentences.
- Specific numbers instead of adjectives. Write "92 percent on 400 held-out frames", not "high accuracy".
- Name what does not work as plainly as what does.
- Every claim must be traceable to something in the repository: a file, a script output or a commit.

**README.md** is read by non-engineers evaluating a venture, not only by developers. It states these four things, in this order:
1. What the project is.
2. What currently runs.
3. What does not.
4. How to run the demo.

Nothing aspirational.

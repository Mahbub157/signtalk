Form answers for the Sears think[box] Embedded AI Microgrant final report.
Each field below is plain text, ready to paste. Copy only the text between the lines of dashes.
The full report with diagram and tables is report/signtalk-final-report.pdf.


FIELD 1. PROJECT SUMMARY
------------------------------------------------------------
SignTalk is a wearable that turns hand shapes into spoken words: a glove that reads fingerspelled letters and speaks them aloud, so that a Deaf or non-verbal person can be understood by someone who does not sign. The glove is designed: a flex sensor on each finger, a motion sensor on the back of the hand, a thumb contact switch, and an ESP32-S3 board on the wrist that sends 12 numbers to the software. This semester built the software that turns those numbers into speech. It runs end to end today and was tested on two substitute sensors, invented data and a laptop webcam. The glove for this version is not yet built.

SignTalk began in 2025 in Bangladesh, where it reached a first prototype glove with a hardware team. This semester the project restarted at Case Western Reserve University with one person and no hardware team. Nothing from the earlier prototype, hardware or data, is in this repository. This report covers the work done under this grant.

WHAT EXISTS
SignTalk is written in Python and runs on a MacBook. It has five stages.
1. Sensor. Produces 12 numbers per reading: the bend of each finger (5), the tilt of the hand (3), how fast it is turning (3), and whether the thumb touches the index finger (1). This is the layout planned for the glove.
2. Features. Groups 10 consecutive readings into a window and summarises each number by its average, spread, minimum and maximum: 48 numbers per window.
3. Classifier. A random forest: 100 small decision trees that each vote for a letter. It outputs a letter and a confidence from 0 to 1.
4. Word assembler. A letter counts only after 3 agreeing guesses in a row, each at least 0.6 confident. One second with no letter ends the word.
5. Speech. Speaks the word through the Mac's built-in say command, with no internet connection.
Five letters are supported: A, B, C, L and Y. Most pairs differ by a full bend of at least one finger, which flex sensors can detect. C is the exception: every finger is half bent.

HARDWARE STATUS
No glove was built during this grant, and no sensor reading in this repository came from a glove. Nothing was tested on glove hardware.
- ESP32-S3 Sense board, from think[box]: received 22 October 2026 (shipping delay), box opened, connected to a computer, never flashed.
- Basic Starter Kit for ESP32, from think[box]: received 22 October 2026, unused.
- Seeed Studio XIAO Starter Kit, from think[box]: received 22 October 2026, unused.
- Flex sensors, motion sensor (IMU), contact switch: never purchased, planned only.
- Glove firmware: not written.
- $50 think[box] materials credit: not received.
There were two causes. First, there was no hardware team. The project restarted at Case Western this semester with one person, and attempts to find someone to help with the electronics did not succeed, so nobody did the wiring. Second, the laptop available during the semester was old. The development tools were tried on it and did not run properly. A replacement was bought the week of 1 December.
The award was accepted on 23 September 2026. All of the software was written on 2 December 2026 in one working session. The repository's commit history from that day records the order of the work.

THE DESIGN
Nothing after the sensor knows which sensor it is reading. Every sensor produces the same 12-number reading, and the features, classifier, assembler and speech code ran unchanged on both substitute sensors. A glove would need one new file that turns its signals into the same 12 numbers, plus its own training recordings, because a trained model does not carry over from one sensor to another.

HOW THE WORK WENT, IN ORDER
1. Synthetic sensor. Wrote the 12-number reading format and a source that invents readings for each letter, with noise and with movement between letters, to have labelled data while no real sensor existed.
2. Speech. Used the Mac's say command. It worked on the first attempt.
3. Features and training. Trained on 300 seconds of invented data and tested on a separate 60-second stream. Accuracy 0.871 on 599 windows. Every error was a letter confused with the movement between letters.
4. Classifier and word assembler. A double letter was fragile: "BALL" came out as "BAL" in 1 of 10 runs.
5. End-to-end demo. On invented data it spells and speaks "CAB CLAY BAY" correctly in 17.1 seconds.
6. Webcam substitute sensor. Used MediaPipe, a free Google library that finds 21 points on a hand in a camera image. It installed without errors but needed a separate 7.8 MB model file. macOS first refused camera access until permission was granted. The first live run found a hand in 103 of 258 images (40 percent). A still, open hand was found in 299 of 299 images, so the misses came from movement, not lighting.
7. Recording. 8 webcam sessions, 3,882 frames, a hand found in every frame. C read closer to B than planned, so two more C sessions were recorded. A sixth label, TRANSITION, was added for the movement between letters.
8. Training on webcam data. The first 70 percent of each recording trained the model and the last 30 percent tested it. Accuracy 0.988 on 84 windows. This figure is optimistic: training and test frames come from the same recordings, seconds apart, same person and light. It does not measure a new session or a new person.
9. Test on other people's hands. On 2,015 samples from a public dataset recorded by other people, without retraining, the webcam model scored 0.199, the same as guessing one of five letters. The cause was investigated. The public files store flat image positions, not the 3-D positions the model was trained on. Reading the same hand in both formats showed the format difference accounts for 80 percent of the gap in finger-bend values (letters A and B). A follow-up trained in the public format could only use A and B, and both formats scored 804 of 804, which could not separate the causes.
10. Live webcam to speech. Recorded webcam frames held out from training, replayed through all five stages, spelled "CAB LAB BAY CLAY" correctly, 13 of 13 letters. Three live runs with a person signing at the camera were then made.
11. Firmware. Not written. No sensors were purchased.

MEASURED FINGER BEND PER LETTER (webcam substitute, 0 straight to 1 fully bent; thumb, index, middle, ring, pinky)
A: 0.18, 0.92, 1.00, 0.99, 0.90
B: 0.45, 0.32, 0.27, 0.19, 0.22
C, three sessions: 0.44, 0.45, 0.38, 0.35, 0.30 / 0.47, 0.51, 0.50, 0.42, 0.36 / 0.39, 0.54, 0.52, 0.46, 0.40
L: 0.31, 0.34, 1.00, 1.00, 0.89
Y: 0.25, 0.89, 1.00, 0.79, 0.25
These are the shapes a glove's flex sensors would need to tell apart. A thumb folded across the palm reads only 0.45, because the webcam measures the base of the thumb poorly.

WHAT DOES NOT WORK YET
- There is no glove for this version yet.
- Live recognition is not yet reliable. In three live runs, 281.9 seconds in total, the pipeline worked from camera to speech and every letter it committed was spoken. But it committed only 8 letters, and no word grew longer than one letter. The signer had no ASL training, so live hand shapes may differ from the recorded ones. The model learned from one short recording per letter.
- On the public dataset from other people it scored 0.199, at chance, mostly because of the format mismatch. Whether it works on other people once the formats match has not been tested.
- Five letters, one person, one room, one day, about 10 seconds of recording per letter (30 for C).
- macOS only.

WHAT THE GLOVE STILL NEEDS
Buy 5 flex sensors, a 6-axis motion sensor and a contact switch and wire them to the ESP32-S3. Write firmware that sends the 12 numbers over USB. Write signtalk/sensors/glove.py to read them. Record glove sessions of the five letters from more than one person and train a glove model.

HOW TO RECREATE IT
On a Mac with Python 3.12:
git clone https://github.com/Mahbub157/signtalk.git
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/demo.py
Webcam: scripts/collect.py records each letter, python -m signtalk.model.train_camera trains, scripts/live_demo.py runs live. Setup steps are in README.md.
------------------------------------------------------------


FIELD 2. PROJECT RESOURCES AND DOCUMENTATION
------------------------------------------------------------
Code repository (public): https://github.com/Mahbub157/signtalk
All code, documents and saved results. The commit history records each build step on 2 December 2026.

Video: demo.mov, attached to this submission. A Screen recording of the synthetic end-to-end demo running in Terminal, with its speech output. Invented data, not a glove and not the webcam.

Report: signtalk-final-report.pdf, attached. Includes a design drawing of the planned glove, the architecture diagram, charts of the test results, hand-tracking images, the full results table and the measured finger-bend values.

In the repository:
README.md: what the project is, what runs, what does not, how to run the demo.
docs/architecture.md: the stages, the 12-number layout, why the sensor can be swapped.
docs/hardware-status.md: hardware received, what was done with it, webcam measurements.
docs/bill-of-materials.md: parts received, parts planned, software used with licences.
docs/results/: the saved output behind every number in the report.
scripts/demo.py: synthetic end-to-end demo with speech.
scripts/live_demo.py: live webcam to speech, and a replay mode that needs no camera.

Public dataset used for testing only: ASL Alphabet Hand Landmarks by borisgraudt on Kaggle, version 1, public domain (CC0).

No photographs of hardware exist. The glove drawing in the report is a design drawing, not a photograph. No hardware demonstration exists.
------------------------------------------------------------


FIELD 3. FEEDBACK: OVERALL EXPERIENCE
------------------------------------------------------------
I appreciated that the program provided hardware from the start. The ESP32-S3 Sense board and the two starter kits gave me a development platform without having to source one myself.

The Discord channel was a nice touch. Reading other grantees' introductions gave me a sense of what others were working on. Access to the Sears think[box] space and its other resources is also a real benefit of the program.

The board and kits arrived on 22 October 2026, about a month after the award, because of shipping delays, which shortened the time available for hardware work. I also did not receive the $50 materials credit.

SignTalk started in 2025 in Bangladesh, where I worked with a hardware team and built a first prototype glove. Starting again at Case Western this semester, I did not yet have that network, and I struggled to find someone to help with the hardware. So I focused on the software and built it to work with the glove once the hardware is ready.
------------------------------------------------------------


FIELD 4. FEEDBACK: PROGRAM IMPROVEMENTS
------------------------------------------------------------
One suggestion would be an in-person kickoff meeting or small event for grantees early in the semester. It would be a chance to learn about each other's projects in more detail than a Discord introduction allows.

It could also help grantees find collaborators. Someone new to campus, as I was, might meet people with hardware experience who are interested in helping. I think this could make a real difference for teams that are missing a particular skill.
------------------------------------------------------------

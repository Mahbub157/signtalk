# Flashing the board: first test

This loads `firmware/flash_test/flash_test.ino` onto the Seeed Studio XIAO ESP32-S3 Sense.

Time needed: about 30 to 60 minutes, most of it downloads.

## 1. Install the Arduino command-line tool and the ESP32 board package

```bash
cd /Volumes/Workspace/signtalk
brew install arduino-cli
arduino-cli config init --overwrite
arduino-cli config add board_manager.additional_urls https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
arduino-cli core update-index
arduino-cli core install esp32:esp32
```

## 2. Plug in the board and find its port

Use a USB-C cable that carries data, not a charge-only cable.

```bash
arduino-cli board list
```

Look for a line with `/dev/cu.usbmodem...`. Use that name below in place of `PORT`.

## 3. Compile and upload

```bash
cd /Volumes/Workspace/signtalk
arduino-cli compile --fqbn esp32:esp32:XIAO_ESP32S3 firmware/flash_test
arduino-cli upload --fqbn esp32:esp32:XIAO_ESP32S3 -p PORT firmware/flash_test
```

If the upload fails to connect: hold the small B (boot) button on the board, plug the cable in, release the button, then run the upload command again.

## 4. Check it runs

The orange LED on the board should blink. Then watch what the board prints:

```bash
arduino-cli monitor -p PORT -c baudrate=115200
```

You should see `SignTalk flash test: board is running.` followed by lines like `flex0,2048`. With a potentiometer wired to A0, the number changes as you turn the knob. Press Ctrl+C to stop.

Take a photo of the board with the LED on, and a screenshot of the printed numbers.

## 5. Save and push

```bash
cd /Volumes/Workspace/signtalk
git add -A
git commit -m "Record first flash of the ESP32-S3 board"
git push
```

## Result

The board was flashed and tested on 4 December 2026, as reported by Mahbub Ahmed. A test program was loaded and ran. Whether it was this sketch or another test program is not recorded here.

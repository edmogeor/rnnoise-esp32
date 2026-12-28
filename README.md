<div align="center">
  <h1>rnnoise-esp32</h1>
  <p>Remove background noise from speech, on an ESP32-S3.</p>
  <p>
    <a href="https://github.com/edmogeor/rnnoise-esp32/actions/workflows/ci.yml">
      <img src="https://github.com/edmogeor/rnnoise-esp32/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI" />
    </a>
    <a href="https://github.com/edmogeor/rnnoise-esp32/releases">
      <img src="https://img.shields.io/github/v/release/edmogeor/rnnoise-esp32?include_prereleases" alt="Latest release" />
    </a>
    <a href="LICENSE">
      <img src="https://img.shields.io/badge/License-BSD--3--Clause-blue.svg" alt="License: BSD-3-Clause" />
    </a>
  </p>
</div>

An unofficial port of [RNNoise](https://github.com/xiph/rnnoise), a small neural network that cleans up speech, rewritten around the ESP32-S3's SIMD instructions. It runs entirely on the chip, and works with ESP-IDF and Arduino.

> [!NOTE]
> This has only been run in Espressif's emulator so far, so its speed on a real board is not known yet. If you try it, please [share your benchmark result](https://github.com/edmogeor/rnnoise-esp32/issues/new/choose).

## Features

- Full 48 kHz audio, with 10 ms of delay.
- About 22 KB of internal RAM with PSRAM, or 37 KB without.
- About 7 times fewer instructions than the original.
- The same noise reduction as the original, to within 0.06 dB on 64 test clips.
- The same functions as the original, and a voice probability for each frame.

## Get started

### ESP-IDF

You need ESP-IDF 5.5 or newer. From your project folder:

```sh
git clone https://github.com/edmogeor/rnnoise-esp32 components/rnnoise-esp32
```

### Arduino

You need the ESP32 core by Espressif, version 3.3 or newer. Download this repository as a ZIP, then choose **Sketch > Include Library > Add .ZIP Library**.

### Use it

```c
#include "rnnoise.h"

DenoiseState *st = rnnoise_create(NULL);
float frame[480];                       // 10 ms of 48 kHz mono, scaled to +-32768
float voice = rnnoise_process_frame(st, frame, frame);
rnnoise_destroy(st);
```

Turn on PSRAM in your project if the board has it. Give the task that calls this at least 4 KB of stack. Create the state only while you need it, as destroying it frees all but 10 KB.

## Performance

| | With PSRAM | Without |
| --- | --- | --- |
| Internal RAM, always | 10 KB | 10 KB |
| Internal RAM for each stream | 12 KB | 27 KB |
| PSRAM, shared by all streams | 97 KB | None |
| PSRAM for each stream | 15 KB | None |
| Flash | 109 KB | 109 KB |

Each 10 ms frame takes about 282,000 instructions, against 1.93 million for the original. It also reads 96 KB of weights, which should take about 1.2 ms from octal PSRAM at 80 MHz, and longer from flash. Together that suggests 25% or more of one core at 240 MHz, but this is an estimate.

To time it on your board with ESP-IDF:

```sh
cd benchmark
idf.py set-target esp32s3
idf.py flash monitor
```

With Arduino, run the **Benchmark** example.

## Limitations

- Audio must be 48 kHz mono, in frames of 480 samples.
- It uses the RNNoise v0.1.1 model. The v0.2 models are newer, but read over 1 MB of weights for each frame, which is too much for the ESP32-S3 in real time.
- Other models cannot be loaded.
- The output is very close to the original's, but not identical. It matched to between 34 and 81 dB on the recordings tested.

## Development

| Command | What it does |
| --- | --- |
| `test/run.sh path/to/rnnoise-v0.1.1` | Compares the output with the original on your computer. Add your own 48 kHz mono 16-bit raw recordings to test those instead. |
| `test/qemu.sh` | Builds for the ESP32-S3 and runs it in the emulator. Needs Docker. |

Get the original with `git clone -b v0.1.1 https://github.com/xiph/rnnoise`.

## Donations

Feel free to donate if you'd like to support development.

<a href="https://www.buymeacoffee.com/edmogeor" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me A Coffee" style="height: 60px !important;width: 217px !important;" /></a>

## License

[BSD-3-Clause](LICENSE), the same as RNNoise. RNNoise is by Jean-Marc Valin, Mozilla, the Xiph.Org Foundation and others, who are not involved in this port and do not endorse it.

## AI disclosure

AI tools assist with development and testing. All code is reviewed by the maintainer before release.

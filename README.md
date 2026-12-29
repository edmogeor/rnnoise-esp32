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
> It takes 31% to 38% of one core, depending on [the cache setting](#set-64-byte-cache-lines), on the one board it has been timed on. It has not been tried with a live microphone yet. If you use it, please [share your benchmark result](https://github.com/edmogeor/rnnoise-esp32/issues/new/choose).

## Features

- Full 48 kHz audio in 20 ms frames. Latency is about 40 ms: 20 ms to fill a frame, and 20 ms in the denoiser.
- A compact RNNoise v0.2 model, made with knowledge distillation and quantization-aware training, with mostly INT4 weights.
- About 22 KB of internal RAM with PSRAM, or 51 KB without.
- The original's main functions, and a voice probability for each frame.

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
#include <stdlib.h>
#include "rnnoise.h"

// Your own functions, such as for I2S. Each handles 960 samples, 20 ms of 48 kHz mono.
void read_audio(int16_t *samples);
void write_audio(const int16_t *samples);

void denoise_task(void *arg)
{
    static int16_t audio[960];
    DenoiseState *st = rnnoise_create(NULL);
    if (!st) abort();  // not enough memory

    while (1) {
        read_audio(audio);
        rnnoise_process_frame(st, audio, audio);  // returns the chance of speech, 0 to 1
        write_audio(audio);
    }
}
```

The output is one frame behind the input. For a recording, drop the first frame of output, and pass in one frame of silence at the end to get the last of the audio. When you are finished, call `rnnoise_destroy(st)`.

Turn on PSRAM in your project if the board has it. Give the task that calls this at least 4 KB of stack. Create the state only while you need it, as destroying it frees all but 11 KB.

## Performance

| | With PSRAM | Without |
| --- | --- | --- |
| Internal RAM, always | 11 KB | 11 KB |
| Internal RAM for each stream | 12 KB | 41 KB |
| PSRAM, shared by all streams | 222 KB | None |
| PSRAM for each stream | 29 KB | None |
| Flash | 233 KB | 233 KB |

Time for each 20 ms frame, on an ESP32-S3-WROOM-1-N16R8 (octal PSRAM) at 240 MHz, with Wi-Fi connected but idle:

| Weights in | Cache line | Average | Slowest | Average share of one core |
| --- | --- | --- | --- | --- |
| **PSRAM** | **64 bytes** | **6.2 ms** | **7.4 ms** | **31%** |
| PSRAM | 32 bytes (default) | 7.5 ms | 9.5 ms | 38% |
| Flash | 64 bytes | 10.7 ms | 13.0 ms | 53% |
| Flash | 32 bytes (default) | 12.2 ms | 14.5 ms | 61% |

The weights are read from flash when there is no PSRAM. Most of the time goes on waiting for them, so longer cache lines help.

### Set 64-byte cache lines

With ESP-IDF, add this to `sdkconfig.defaults`:

```
CONFIG_ESP32S3_DATA_CACHE_LINE_64B=y
```

The Arduino core is already compiled with 32 bytes, but you can add this to your sketch:

```cpp
// Runs at startup, in place of the ROM function that sets the cache line size.
extern "C" void IRAM_ATTR rom_config_data_cache_mode(uint32_t size, uint8_t ways, uint8_t) {
  ((void (*)(uint32_t, uint8_t, uint8_t))0x40001a28)(size, ways, 64);
}
```

> [!WARNING]
> The Arduino version is a workaround, not something Espressif supports. It affects the whole program, and has only been tested briefly, with version 3.3.12 of the ESP32 core. Test the rest of your project with it.

### Speech quality

Speech quality on 48 noisy recordings, next to the noise reducers in Espressif's [ESP-SR](https://github.com/espressif/esp-sr) 3.0.0. Higher is better:

| | Sample rate | DNSMOS | PESQ | STOI |
| --- | --- | --- | --- | --- |
| Noisy recording | 48 kHz | 2.30 | 1.68 | 74% |
| ESP-SR WebRTC | 16 kHz | 2.37 | 1.85 | 75% |
| ESP-SR NSNet2 | 16 kHz | 2.62 | 2.20 | 78% |
| ESP-SR NSNet4 | 16 kHz | 2.73 | **2.22** | 79% |
| RNNoise v0.1.1 | 48 kHz | 2.56 | 1.93 | 77% |
| **This library** | **48 kHz** | **2.83** | 2.20 | **81%** |
| RNNoise v0.2, full size | 48 kHz | 2.89 | 2.33 | 83% |
| Clean recording | 48 kHz | 3.13 | 4.64 | 100% |

Bold marks the best result on an ESP32-S3. These are DNSMOS P.835 overall, wideband PESQ and extended STOI.

> [!NOTE]
> This test favours this library. The recordings were not used in training, but come from the same speech and noise collections, which ESP-SR's models may never have seen. ESP-SR ran at 16 kHz, which carries sound up to 8 kHz, while this library keeps sound up to 20 kHz. Everything was scored at 16 kHz, so the scores do not show that difference. ESP-SR ran in Espressif's emulator with its default models, and WebRTC in its medium mode. This library's code ran on a computer.

### Time it on your board

With ESP-IDF:

```sh
cd benchmark
idf.py set-target esp32s3
idf.py flash monitor
```

With Arduino, run the **Benchmark** example.

## Model

The model has the RNNoise v0.2 architecture with narrower layers, and was trained from scratch on RNNoise's public speech and noise data.

| | This library | RNNoise v0.2, full size |
| --- | --- | --- |
| Parameters | 368,000 | 2.9 million |
| Convolution / GRU units | 96 / 128 | 128 / 384 |
| Lookahead | 1 frame (10 ms) | 1 frame (10 ms) |

- **Knowledge distillation:** the loss is an equal mix of the ground truth and the output of the full v0.2 model, the teacher.
- **Quantization-aware training (QAT):** the later part of training used quantized weights in the forward pass, with a straight-through estimator.
- **Quantization:** symmetric, with one scale per output channel. Weights are INT4 in the second convolution and the GRUs, and INT8 in the first and last layers. Activations are INT8, except for the input features, which are INT16.

## Limitations

- Audio must be 48 kHz mono and 16-bit, in frames of 960 samples. The original takes `float`, in frames of 480.
- Only `rnnoise_create`, `rnnoise_destroy`, `rnnoise_process_frame` and `rnnoise_get_frame_size` are included, so other models cannot be loaded.
- The output is very close to the original code running the same network, but not identical. It matched to between 35 and 60 dB on the test signals.

## Development

| Command | What it does |
| --- | --- |
| `test/run.sh path/to/rnnoise` | Compares the output with the original code running this network on your computer. Add your own 48 kHz mono 16-bit raw recordings to test those instead. |
| `test/qemu.sh` | Builds for the ESP32-S3 and runs it in the emulator. Needs Docker. |
| `python3 training/train.py` | Trains the model again. Needs an NVIDIA GPU and 95 GB of disk space. |
| `python3 tools/gen_weights.py training/final-96x128.pt` | Packs a trained model for `src/weights.h`. Needs PyTorch. |

Get the original with `git clone https://github.com/xiph/rnnoise && git -C rnnoise checkout 70f1d25`. The `v0.2` tag is older and lacks some fixes, so it does not match.

`tools/gen_weights.py` packs a trained checkpoint into `src/weights.h`.

## Donations

Feel free to donate if you'd like to support development.

<a href="https://www.buymeacoffee.com/edmogeor" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me A Coffee" style="height: 60px !important;width: 217px !important;" /></a>

## License

[BSD-3-Clause](LICENSE), the same as RNNoise. RNNoise is by Jean-Marc Valin, Mozilla, the Xiph.Org Foundation and others, who are not involved in this port and do not endorse it.

## AI disclosure

AI tools assist with development and testing. All code is reviewed by the maintainer before release.

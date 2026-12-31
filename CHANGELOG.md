# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0]

The first full release: RNNoise v0.2 speech denoising for the ESP32-S3, with a smaller model trained for it.

- Cleans 48 kHz, 16-bit audio in 20 ms frames, with about 40 ms of latency.
- Takes 31% to 38% of one core at 240 MHz with octal PSRAM, now timed on a real board.
- Uses about 23 KB of internal RAM and 251 KB of PSRAM, or 51 KB of internal RAM without PSRAM.
- Works with ESP-IDF 5.5 and the Arduino ESP32 core 3.3.

It has been timed on one board, with generated audio. It has not been tried with a live microphone or in long runs yet, so [benchmark results and reports](https://github.com/edmogeor/rnnoise-esp32/issues/new/choose) are very welcome.

### Added since v0.2.0-beta.3

- Timings from a real board, and how to set 64-byte cache lines in ESP-IDF and Arduino, which makes it about 18% faster.

### Changed

- The two 4-bit weights in each byte are now separated exactly, instead of correcting for the overlap elsewhere. The code is simpler, and layer inputs are rounded in slightly finer steps. The board timings are from just before this change, which is expected to add about 0.4% of a core.

## [0.2.0-beta.3]

The sound and the functions are the same as in v0.2.0-beta.2. It has still only been run in Espressif's emulator, so its speed on a real board is not known yet. [Benchmark results](https://github.com/edmogeor/rnnoise-esp32/issues/new/choose) are very welcome.

### Added

- The trained model and the training script, in the repository's `training/` folder.

### Changed

- Skips work on sound above 20 kHz, which is always muted. This saves about 0.3% of the instructions.
- The ZIP download only has what Arduino and ESP-IDF need. The benchmark for ESP-IDF, tests and tools are in the repository.

## [0.2.0-beta.2]

Simpler to use: audio goes in and out as ordinary 16-bit samples. It has still only been run in Espressif's emulator, so its speed on a real board is not known yet. [Benchmark results](https://github.com/edmogeor/rnnoise-esp32/issues/new/choose) are very welcome.

### Changed

- `rnnoise_process_frame` takes `int16_t` samples instead of `float`, and limits loud output for you. This saves each project a 3.8 KB buffer.

### Fixed

- The README example could overflow a small stack.
- The README said that all of the original's functions are included. It has the main four.

## [0.2.0-beta.1]

A new, better sounding model. It has still only been run in Espressif's emulator, so its speed on a real board is not known yet. [Benchmark results](https://github.com/edmogeor/rnnoise-esp32/issues/new/choose) are very welcome.

### Changed

- Each call takes 960 samples (20 ms) instead of 480, and the output is 20 ms behind the input instead of 10.
- The RNNoise v0.1.1 network is replaced by a smaller v0.2 one, trained for this library. It removes more noise and keeps speech clearer.
- It needs more memory: about 124 KB more flash and 139 KB more PSRAM, or 14 KB more internal RAM without PSRAM.

## [0.1.0-beta.1]

First release. It has only been run in Espressif's emulator so far, so its speed on a real board is not known yet. [Benchmark results](https://github.com/edmogeor/rnnoise-esp32/issues/new/choose) are very welcome.

### Added

- RNNoise v0.1.1 speech denoising for the ESP32-S3, with SIMD neural network and pitch search.
- Weights and history are kept in PSRAM when it is available, which leaves about 22 KB of internal RAM in use.
- Packages for ESP-IDF 5.5 and Arduino ESP32 3.3.

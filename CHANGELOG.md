# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0-beta.1]

First release. It has only been run in Espressif's emulator so far, so its speed on a real board is not known yet. [Benchmark results](https://github.com/edmogeor/rnnoise-esp32/issues/new/choose) are very welcome.

### Added

- RNNoise v0.1.1 speech denoising for the ESP32-S3, with SIMD neural network and pitch search.
- Weights and history are kept in PSRAM when it is available, which leaves about 22 KB of internal RAM in use.
- Packages for ESP-IDF 5.5 and Arduino ESP32 3.3.

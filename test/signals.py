"""Writes 5 second test signals to a folder: python3 signals.py folder"""
import array
import math
import random
import sys

random.seed(1)
RATE = 48000


def voice(t):
    """A buzz with a drifting pitch, on and off like speech."""
    if t % 0.8 > 0.5:
        return 0
    phase = 2 * math.pi * (140 * t + 8 * math.sin(3 * t))
    return sum(math.sin(h * phase) / h for h in range(1, 20))


noise = lambda level: random.gauss(0, level)
signals = {
    "voice": lambda t: 5000 * voice(t),
    "voice_noise": lambda t: 5000 * voice(t) + noise(1000),
    "quiet": lambda t: 50 * voice(t) + noise(10),
    "clipped": lambda t: 60000 * voice(t) + noise(9000),
    "gaps": lambda t: 0 if t % 1.03 > 0.5 else 5000 * voice(t) + noise(500),
    "silence": lambda t: 0,
}
for name, f in signals.items():
    pcm = array.array("h", (int(max(-32768, min(32767, f(i / RATE)))) for i in range(5 * RATE)))
    with open(f"{sys.argv[1]}/{name}.raw", "wb") as out:
        pcm.tofile(out)

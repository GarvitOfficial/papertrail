"""The score. Written here, so it carries no third-party rights.

A slow pad in A minor that moves through four chords, a sub bass under it, a soft pulse that
enters with the pattern and leaves for the leakage, and a shimmer that only opens at the two
places the argument lifts. Section gains are read from the cut's own manifest, so the score
follows the edit instead of the edit following the score.

    python3 music.py            # writes seg/music.wav
"""
import json
import os
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEG = os.path.join(HERE, "seg")
SR = 22050          # the bed is all low frequencies; 22 kHz halves the memory

MAN = json.load(open(os.path.join(SEG, "manifest.json")))
TOTAL = MAN["total"]
BOUND = {}
t = 0.0
for r in MAN["scenes"]:
    BOUND[r["name"]] = (t, t + r["total"])
    t += r["total"]

N = int(TOTAL * SR) + SR
tt = np.arange(N) / SR

CHORDS = [  # Am, F, C, G, one bar of eight seconds each
    [110.00, 130.81, 164.81, 220.00],
    [87.31, 110.00, 130.81, 174.61],
    [130.81, 164.81, 196.00, 261.63],
    [98.00, 123.47, 146.83, 196.00],
]
BAR = 8.0


def pad(out):
    for i, chord in enumerate(CHORDS * (int(TOTAL / (BAR * 4)) + 2)):
        start = i * BAR
        a, b = int(start * SR), int((start + BAR * 1.9) * SR)
        if a >= N:
            break
        b = min(b, N)
        seg_t = np.arange(b - a) / SR
        env = np.sin(np.pi * np.clip(seg_t / (BAR * 1.9), 0, 1)) ** 2
        block = np.zeros(b - a, dtype=np.float32)
        for j, f in enumerate(chord):
            amp = 0.30 / (1 + j * 0.55)
            for det in (-0.0015, 0.0, 0.0016):
                block += amp * np.sin(2 * np.pi * f * (1 + det) * seg_t + j)
            block += 0.05 * np.sin(2 * np.pi * f * 2 * seg_t)
        out[a:b] += (block * env).astype(np.float32)
    return out


def sub(out):
    roots = [55.0, 43.65, 65.41, 49.0]
    for i in range(int(TOTAL / BAR) + 2):
        start = i * BAR
        a, b = int(start * SR), min(int((start + BAR) * SR), N)
        if a >= N:
            break
        seg_t = np.arange(b - a) / SR
        f = roots[i % 4]
        env = np.minimum(1, seg_t / 0.8) * np.minimum(1, (b - a) / SR - seg_t)
        out[a:b] += 0.22 * env * np.sin(2 * np.pi * f * seg_t)
    return out


def pulse(out):
    """A soft thump on the beat, 72 to the minute, under the pattern only."""
    a, b = BOUND["ladder"][0], BOUND["model"][1]
    beat = 60.0 / 72
    k = int((b - a) / beat)
    for i in range(k):
        s = a + i * beat
        if s >= N:
            break
        i0 = int(s * SR)
        n = int(0.32 * SR)
        i1 = min(i0 + n, N)
        seg_t = np.arange(i1 - i0) / SR
        f = 58 - 22 * np.clip(seg_t / 0.25, 0, 1)
        env = np.exp(-seg_t / 0.11)
        out[i0:i1] += 0.16 * env * np.sin(2 * np.pi * f * seg_t)
    return out


def shimmer(out):
    """High, quiet, and only where the argument opens up."""
    for name in ("video", "actions", "close"):
        a, b = BOUND[name]
        i0, i1 = int(a * SR), min(int(b * SR), N)
        seg_t = np.arange(i1 - i0) / SR
        env = np.sin(np.pi * np.clip(seg_t / (i1 - i0) * SR, 0, 1)) ** 2
        tone = (0.5 * np.sin(2 * np.pi * 1046.5 * seg_t) +
                0.35 * np.sin(2 * np.pi * 1318.5 * seg_t + 1.0) +
                0.2 * np.sin(2 * np.pi * 1568.0 * seg_t + 2.0))
        out[i0:i1] += 0.030 * env * tone
    return out


def envelope():
    """Where the score is loud, where it gets out of the way, where it stops."""
    g = np.full(N, 0.55)
    # quiet through the opening and the corpus
    g[:int(BOUND["ladder"][0] * SR)] = 0.50
    # build across the pattern
    a, b = BOUND["ladder"][0], BOUND["model"][1]
    g[int(a * SR):int(b * SR)] = np.linspace(0.58, 0.80, int(b * SR) - int(a * SR))
    # lift at the demo-video reveal, then back down
    a, b = BOUND["video"]
    ia, ib = int(a * SR), min(int(b * SR), N)
    x = np.linspace(0, 1, ib - ia)
    g[ia:ib] = 0.74 + 0.26 * np.exp(-((x - 0.62) ** 2) / 0.012)
    # the evidence: steady, a little under the pattern
    a, b = BOUND["model"][1], BOUND["leak"][0]
    g[int(a * SR):int(b * SR)] = 0.70
    # the drop before the leakage: near silence, then a beat of true silence
    a, b = BOUND["leak"]
    ia, ib = int(a * SR), min(int(b * SR), N)
    x = np.linspace(0, 1, ib - ia)
    g[ia:ib] = 0.16 + 0.22 * np.clip((x - 0.75) / 0.25, 0, 1)
    sa, sb = int((a + (b - a) * 0.63) * SR), int((a + (b - a) * 0.68) * SR)
    g[sa:sb] = 0.0
    # settle for the practical section, then let the close breathe
    a = BOUND["actions"][0]
    g[int(a * SR):int(BOUND["ceiling"][1] * SR)] = 0.74
    g[int(BOUND["ceiling"][1] * SR):int(BOUND["close"][0] * SR)] = 0.66
    a, b = BOUND["close"]
    ia, ib = int(a * SR), min(int(b * SR), N)
    g[ia:ib] = np.linspace(0.70, 0.95, ib - ia)
    g[ib:] = 0.95
    # fade the very ends
    f = int(1.5 * SR)
    g[:f] *= np.linspace(0, 1, f)
    g[-f:] *= np.linspace(1, 0, f)
    return g


def soften(x, taps=24):
    """A short moving average: takes the edge off without touching the low end."""
    k = np.hanning(taps).astype(np.float32)
    k /= k.sum()
    return np.convolve(x, k, mode="same").astype(np.float32)


def main():
    voice = np.zeros(N, dtype=np.float32)
    pad(voice)
    sub(voice)
    pulse(voice)
    shimmer(voice)
    voice = soften(voice) * envelope().astype(np.float32)
    peak = np.max(np.abs(voice)) or 1.0
    voice = voice / peak * 0.55
    left = voice
    right = np.roll(voice, int(0.011 * SR)) * 0.98
    stereo = np.stack([left, right], axis=1)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    out = os.path.join(SEG, "music.wav")
    with wave.open(out, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print("wrote", out, f"{len(pcm)/SR:.1f}s")


if __name__ == "__main__":
    main()

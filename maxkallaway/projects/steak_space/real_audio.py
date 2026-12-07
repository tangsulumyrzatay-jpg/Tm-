# Реалистік нұсқаның дыбысы (8,0 с): ауысудағы жылы аккорд, дала желі, көтерілгендегі ауа ағыны,
# бұлттың ішінен өту, ғарыштағы терең тыныштық пен жұмсақ дрон.
import sys
import numpy as np
from scipy.signal import butter, sosfilt
from scipy.io import wavfile

SR, DUR = 44100, 8.0
n = int(SR * DUR); t = np.arange(n) / SR
r = np.random.default_rng(3)
def env(a, b, c, d):
    return np.clip((t - a) / max(b - a, 1e-3), 0, 1) * np.clip((d - t) / max(d - c, 1e-3), 0, 1)
def nf(m): return 440 * 2 ** ((m - 69) / 12)
def bp(x, lo, hi): return sosfilt(butter(2, [lo, hi], 'bandpass', fs=SR, output='sos'), x)
def lp(x, f): return sosfilt(butter(2, f, 'lowpass', fs=SR, output='sos'), x)
L = np.zeros(n); R = np.zeros(n)
nz = r.normal(0, 1, (2, n))

# жылы пад: рахат сәтінен ғарышқа дейін
pe = env(0.3, 1.6, 7.2, 8.0)
for i, m in enumerate([45, 52, 57, 61, 64, 71]):
    for det, ch in ((-0.2, L), (0.2, R)):
        ch += np.sin(2 * np.pi * (nf(m) + det) * t + i) * pe * 0.03
# жұмсақ қоңырау (ауысу)
def bell(t0, m, amp, pan):
    tt = np.clip(t - t0, 0, None); f = nf(m)
    x = (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(2 * np.pi * f * 2.0 * tt) * np.exp(-tt * 4)) * np.exp(-tt * 1.3) * (t >= t0)
    L[:] += x * amp * (1 - pan); R[:] += x * amp * pan
for k, m in enumerate([69, 73, 76, 81]):
    bell(0.9 + k * 0.12, m, 0.05, 0.3 + 0.13 * k)
# дала желі + шөптің сыбдыры
we = env(0.9, 1.8, 3.6, 4.4)
gust = 0.7 + 0.3 * np.sin(2 * np.pi * 0.4 * t)
L += lp(nz[0], 600) * we * gust * 0.05 + bp(nz[0], 2500, 7000) * we * gust * 0.012
R += lp(nz[1], 600) * we * gust * 0.05 + bp(nz[1], 2500, 7000) * we * gust * 0.012
# бірнеше шынайы емес құсты емес — алыстағы жалғыз бозторғай сияқты жұмсақ шиқыл
for k in range(6):
    t0 = 1.6 + k * 0.33 + r.uniform(0, 0.1); dur = 0.09
    m = (t >= t0) & (t < t0 + dur); tt = t[m] - t0
    f = 3400 + 900 * np.sin(np.pi * tt / dur * 2)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * tt / dur) ** 2 * 0.012
    L[m] += x * 0.4; R[m] += x * 0.6
# көтерілу: ауа ағыны (жоғарылайтын шу жолақтары)
bands = [(150, 400), (300, 800), (600, 1600), (1200, 3200), (2500, 6000)]
pos = np.clip((t - 3.6) / 2.0, 0, 1) * (len(bands) - 1)
ae = env(3.5, 4.3, 5.3, 6.0)
for i, (lo, hi) in enumerate(bands):
    w = np.clip(1 - np.abs(pos - i), 0, 1)
    L += bp(nz[0], lo, hi) * w * ae * 0.07; R += bp(nz[1], lo, hi) * w * ae * 0.07
# бұлттың ішінен өту — қалың «шуу»
ce = np.exp(-((t - 4.35) / 0.3) ** 2)
L += lp(nz[1], 1200) * ce * 0.08; R += lp(nz[0], 1200) * ce * 0.08
# ғарыш: терең дрон және жоғарғы шиммер
se = env(5.6, 6.4, 7.4, 8.0)
dr = np.sin(2 * np.pi * nf(33) * t) * 0.6 + np.sin(2 * np.pi * nf(40) * t) * 0.3
L += dr * se * 0.07; R += dr * se * 0.07
sh = sum(np.sin(2 * np.pi * nf(m) * t + m) for m in (88, 93, 95)) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * t))
L += sh * se * 0.006; R += sh * se * 0.006

def verb(x):
    y = x.copy()
    for d, g in ((0.031, 0.3), (0.053, 0.27), (0.079, 0.22), (0.127, 0.18), (0.191, 0.13), (0.283, 0.09)):
        k = int(d * SR); y[k:] += x[:-k] * g
    return y
out = np.stack([verb(L), verb(R)], 1)
out *= np.clip((DUR - t) / 0.5, 0, 1)[:, None] * np.clip(t / 0.05, 0, 1)[:, None]
out /= max(np.abs(out).max(), 1e-6) / 0.6
wavfile.write(sys.argv[1], SR, (out * 32767).astype(np.int16))

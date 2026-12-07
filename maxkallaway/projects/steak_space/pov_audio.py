# POV нұсқаның дыбысы (8,8 с): көз жұмылғанда тыныштық, ашылғанда теңіз бен ұшу желі,
# жоғары көтерілу, бұлт, ғарыштағы күн шығуы. Негізі real_audio.py: ауысудағы жылы аккорд, дала желі, көтерілгендегі ауа ағыны,
# бұлттың ішінен өту, ғарыштағы терең тыныштық пен жұмсақ дрон.
import sys
import numpy as np
from scipy.signal import butter, sosfilt
from scipy.io import wavfile

SR, DUR = 44100, 8.8
n = int(SR * DUR); t = np.arange(n) / SR
r = np.random.default_rng(3)
def env(a, b, c, d):
    return np.clip((t - a) / max(b - a, 1e-3), 0, 1) * np.clip((d - t) / max(d - c, 1e-3), 0, 1)
def nf(m): return 440 * 2 ** ((m - 69) / 12)
def bp(x, lo, hi): return sosfilt(butter(2, [lo, hi], 'bandpass', fs=SR, output='sos'), x)
def lp(x, f): return sosfilt(butter(2, f, 'lowpass', fs=SR, output='sos'), x)
L = np.zeros(n); R = np.zeros(n)
nz = r.normal(0, 1, (2, n))

# жылы пад: көз ашылғаннан соңына дейін
pe = env(0.8, 2.0, 8.0, 8.8)
for i, m in enumerate([45, 52, 57, 61, 64, 71]):
    for det, ch in ((-0.2, L), (0.2, R)):
        ch += np.sin(2 * np.pi * (nf(m) + det) * t + i) * pe * 0.028
# көз жұмылғанда — жүрек соғысы (екі рет)
for t0 in (0.35, 0.65):
    for dt, a in ((0, 1.0), (0.16, 0.6)):
        tt = np.clip(t - t0 - dt, 0, None)
        x = np.sin(2 * np.pi * 52 * tt) * np.exp(-tt * 22) * (t >= t0 + dt) * 0.25 * a
        L[:] += x; R[:] += x
# су асты: тұншыққан гуіл мен көпіршіктер, сосын су бетін жарып шыққандағы шалпыл
ue = env(0.8, 0.95, 1.15, 1.3)
L += lp(nz[0], 300) * ue * 0.12; R += lp(nz[1], 300) * ue * 0.12
for k in range(14):
    t0 = 0.82 + k * 0.03 + r.uniform(0, 0.02); tt = np.clip(t - t0, 0, None)
    f = r.uniform(500, 1400) * (1 + tt * 8)
    x = np.sin(2 * np.pi * f * tt) * np.exp(-tt * 40) * (t >= t0) * 0.03
    L[:] += x * r.uniform(0.3, 0.7); R[:] += x * r.uniform(0.3, 0.7)
sp = np.exp(-np.clip(t - 1.25, 0, None) * 6) * (t >= 1.25)
L += bp(nz[0], 800, 9000) * sp * 0.22; R += bp(nz[1], 800, 9000) * sp * 0.22
for k in range(10):   # тамшылардың тамуы
    t0 = 1.45 + k * 0.11 + r.uniform(0, 0.05); tt = np.clip(t - t0, 0, None)
    f = r.uniform(1400, 2600) * (1 + tt * 12)
    x = np.sin(2 * np.pi * f * tt) * np.exp(-tt * 55) * (t >= t0) * 0.025
    L[:] += x * 0.5; R[:] += x * 0.5
# судан шыққанда: ауа ағыны + теңіз
we = env(1.25, 1.6, 3.7, 4.4)
wave = 0.6 + 0.4 * np.sin(2 * np.pi * 0.35 * t) ** 2
L += lp(nz[0], 500) * we * wave * 0.07 + bp(nz[0], 1500, 6000) * we * wave * 0.018
R += lp(nz[1], 500) * we * wave * 0.07 + bp(nz[1], 1500, 6000) * we * wave * 0.018
fw = env(1.3, 1.8, 3.6, 4.2)   # бетке соққан жел (ұшу)
L += bp(nz[1], 250, 900) * fw * 0.04; R += bp(nz[0], 250, 900) * fw * 0.04
# көтерілу: жоғарылайтын ауа ағыны
bands = [(150, 400), (300, 800), (600, 1600), (1200, 3200), (2500, 6000)]
pos = np.clip((t - 3.7) / 1.9, 0, 1) * (len(bands) - 1)
ae = env(3.6, 4.3, 5.2, 5.9)
for i, (lo, hi) in enumerate(bands):
    w = np.clip(1 - np.abs(pos - i), 0, 1)
    L += bp(nz[0], lo, hi) * w * ae * 0.07; R += bp(nz[1], lo, hi) * w * ae * 0.07
ce = np.exp(-((t - 4.4) / 0.3) ** 2)
L += lp(nz[1], 1200) * ce * 0.08; R += lp(nz[0], 1200) * ce * 0.08
# ғарыш: терең дрон, күн шыққанда жарқын шиммер
se = env(5.7, 6.3, 8.0, 8.8)
dr = np.sin(2 * np.pi * nf(33) * t) * 0.6 + np.sin(2 * np.pi * nf(40) * t) * 0.3
L += dr * se * 0.07; R += dr * se * 0.07
sun = env(6.0, 6.5, 7.6, 8.6)
sh = sum(np.sin(2 * np.pi * nf(m) * t + m) for m in (81, 85, 88, 93)) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.5 * t))
L += sh * sun * 0.012; R += sh * sun * 0.012
def bell(t0, m, amp, pan):
    tt = np.clip(t - t0, 0, None); f = nf(m)
    x = np.sin(2 * np.pi * f * tt) * np.exp(-tt * 1.2) * (t >= t0)
    L[:] += x * amp * (1 - pan); R[:] += x * amp * pan
for k, m in enumerate([69, 76, 81, 88]):
    bell(6.1 + k * 0.1, m, 0.045, 0.3 + 0.13 * k)

def verb(x):
    y = x.copy()
    for d, g in ((0.031, 0.3), (0.053, 0.27), (0.079, 0.22), (0.127, 0.18), (0.191, 0.13), (0.283, 0.09)):
        k = int(d * SR); y[k:] += x[:-k] * g
    return y
out = np.stack([verb(L), verb(R)], 1)
out *= np.clip((DUR - t) / 0.5, 0, 1)[:, None] * np.clip(t / 0.05, 0, 1)[:, None]
out /= max(np.abs(out).max(), 1e-6) / 0.6
wavfile.write(sys.argv[1], SR, (out * 32767).astype(np.int16))

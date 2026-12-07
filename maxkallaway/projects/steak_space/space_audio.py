# Анимацияға дыбыс: жылы аккорд + қоңырау (рахат), құстар (табиғат), көтерілу ысқырығы, ғарыш дроны, жұлдыз «дың».
import sys
import numpy as np
from scipy.signal import butter, sosfilt
from scipy.io import wavfile

SR, DUR = 44100, 7.5
n = int(SR * DUR); t = np.arange(n) / SR
r = np.random.default_rng(1)
def env(a, b, c, d):  # трапеция: a→b өседі, c→d өшеді
    return np.clip((t - a) / max(b - a, 1e-3), 0, 1) * np.clip((d - t) / max(d - c, 1e-3), 0, 1)
def nf(f): return 440 * 2 ** ((f - 69) / 12)
L = np.zeros(n); R = np.zeros(n)

# 1) жылы пад аккорд (Cmaj9), стереода сәл бөлек
pad_env = env(0.0, 1.2, 6.9, 7.5)
for i, m in enumerate([48, 55, 64, 71, 74]):
    f = nf(m)
    for det, side in ((-0.15, 0), (0.15, 1)):
        x = np.sin(2 * np.pi * (f + det) * t + i) * 0.5 + 0.15 * np.sin(4 * np.pi * (f + det) * t)
        (L if side == 0 else R)[:] += x * pad_env * 0.045
# ғарышта төменгі дрон
drone = np.sin(2 * np.pi * nf(36) * t) + 0.5 * np.sin(2 * np.pi * nf(43) * t)
L += drone * env(5.2, 6.0, 7.0, 7.5) * 0.06; R += drone * env(5.2, 6.0, 7.0, 7.5) * 0.06

# 2) рахат сәтіндегі қоңырау арпеджиосы
def bell(t0, m, amp, pan=0.5):
    f = nf(m); tt = np.clip(t - t0, 0, None)
    x = (np.sin(2 * np.pi * f * tt) + 0.4 * np.sin(2 * np.pi * f * 2.76 * tt) * np.exp(-tt * 3)) * np.exp(-tt * 1.6) * (t >= t0)
    L[:] += x * amp * (1 - pan); R[:] += x * amp * pan
for k, m in enumerate([76, 79, 84, 88]):
    bell(0.05 + k * 0.14, m, 0.09, 0.3 + 0.13 * k)

# 3) құстардың шиқылы (табиғат)
for k in range(14):
    t0 = r.uniform(1.0, 3.6); dur = r.uniform(0.06, 0.14); f0 = r.uniform(2600, 4200)
    for rep in range(r.integers(1, 4)):
        s0 = t0 + rep * dur * 1.3
        m = (t >= s0) & (t < s0 + dur)
        tt = t[m] - s0
        f = f0 + 1800 * np.sin(np.pi * tt / dur) * r.choice([-1, 1])
        x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * tt / dur) ** 2 * 0.03
        pan = r.uniform(0.1, 0.9)
        L[m] += x * (1 - pan); R[m] += x * pan

# 4) көтерілу ысқырығы — жоғары қарай жылжитын шу жолақтары
noise = r.normal(0, 1, (2, n))
bands = [(200, 500), (400, 900), (800, 1800), (1500, 3500), (3000, 7000)]
pos = np.clip((t - 3.2) / 2.6, 0, 1) * (len(bands) - 1)
wh_env = env(3.1, 4.4, 5.4, 6.2)
for i, (lo, hi) in enumerate(bands):
    sos = butter(2, [lo, hi], 'bandpass', fs=SR, output='sos')
    w = np.clip(1 - np.abs(pos - i), 0, 1)
    L += sosfilt(sos, noise[0]) * w * wh_env * 0.05
    R += sosfilt(sos, noise[1]) * w * wh_env * 0.05
# жеңіл «сиқыр» жарқылдары көтерілгенде
for k in range(18):
    bell(r.uniform(3.4, 6.2), r.choice([84, 86, 88, 91, 93, 96]), 0.022, r.uniform(0.1, 0.9))

# 5) жұлдызға айналу — жарқын «дың» + шиммер
bell(6.9, 96, 0.13, 0.5); bell(6.9, 91, 0.08, 0.35); bell(6.95, 100, 0.05, 0.65)

# жұмсақ реверб (бірнеше кешіктірілген көшірме)
def verb(x):
    y = x.copy()
    for d, g in ((0.037, 0.35), (0.059, 0.3), (0.083, 0.25), (0.131, 0.2), (0.197, 0.15), (0.29, 0.1)):
        k = int(d * SR); y[k:] += x[:-k] * g
    return y
L, R = verb(L), verb(R[::-1])[::-1] * 0 + verb(R)
out = np.stack([L, R], 1)
fade = np.clip((DUR - t) / 0.4, 0, 1)[:, None]
out *= fade
out /= max(np.abs(out).max(), 1e-6) / 0.6
wavfile.write(sys.argv[1], SR, (out * 32767).astype(np.int16))

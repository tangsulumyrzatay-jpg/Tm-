"""Дыбыс эффектілері (өзіміз синтездейміз, авторлық құқық жоқ). 48 кГц стерео numpy массивтері."""
import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
rng = np.random.default_rng(11)


def _t(d):
    return np.arange(int(d * SR)) / SR


def _bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], 'band', fs=SR, output='sos'), x)


def _hp(x, fc, order=2):
    return sosfilt(butter(order, fc, 'high', fs=SR, output='sos'), x)


def _st(x, width=0.0):
    d = int(0.008 * SR)
    r = np.concatenate([np.zeros(d), x])[:len(x)] if width else x
    return np.stack([x, (1 - width) * x + width * r], 1)


def ding():
    """Сыйлық: жылтыраған қоңырау арпеджиосы (G6–C7–E7) + жарқыл."""
    out = np.zeros(int(1.4 * SR))
    for i, f in enumerate((1568.0, 2093.0, 2637.0)):
        t = _t(1.2)
        tone = (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * 9)
                + 0.15 * np.sin(2 * np.pi * f * 5.4 * t) * np.exp(-t * 18))
        tone *= np.exp(-t * 4.5) * np.minimum(t / 0.002, 1)
        s = int(i * 0.065 * SR)
        out[s:s + len(t)] += tone * (0.5 - 0.06 * i)
    sh = _hp(rng.standard_normal(len(out)), 7000) * np.exp(-np.arange(len(out)) / SR * 5) * 0.08
    sh *= 1 + 0.6 * np.sin(2 * np.pi * 23 * np.arange(len(out)) / SR)
    x = out + sh
    return _st(x / np.abs(x).max() * 0.5, 0.5)


def whoosh(d=0.6):
    """Ауысу: шудың жиілігі жоғары-төмен жылжиды; шыңы ортасында."""
    n = int(d * SR)
    t = np.arange(n) / n
    noise = rng.standard_normal(n)
    bands = [(200, 600), (600, 1800), (1800, 5000), (5000, 11000)]
    x = np.zeros(n)
    for k, (lo, hi) in enumerate(bands):
        c = 0.30 + 0.12 * k                       # жоғарғы жолақ кейінірек шығады
        env = np.exp(-((t - c) / 0.16) ** 2)
        x += _bp(noise, lo, hi) * env * (1.0 - 0.15 * k)
    x *= np.sin(np.pi * t) ** 0.8
    x = x / np.abs(x).max() * 0.45
    pan = np.linspace(-0.6, 0.6, n)                # солдан оңға ұшады
    return np.stack([x * (1 - pan) / 1.3, x * (1 + pan) / 1.3], 1)


def tick_tock(d, period=0.5):
    """Уақыт шектеулі: сағат тықылы."""
    n = int(d * SR)
    x = np.zeros(n)
    k = 0
    for s in np.arange(0, d - 0.03, period):
        f = 2400 if k % 2 == 0 else 1700
        t = _t(0.04)
        c = (np.sin(2 * np.pi * f * t) * 0.7 + _hp(rng.standard_normal(len(t)), 3000) * 0.5) * np.exp(-t * 160)
        i = int(s * SR)
        x[i:i + len(t)] += c[: n - i]
        k += 1
    return _st(x / (np.abs(x).max() + 1e-9) * 0.35)


def notify():
    """WhatsApp-қа жазыңыз: хабарлама 'поп' дыбысы (екі тон, жоғары сырғиды)."""
    out = np.zeros(int(0.45 * SR))
    for i, (f0, f1) in enumerate(((700, 1100), (1050, 1650))):
        t = _t(0.18)
        f = f0 + (f1 - f0) * (1 - np.exp(-t * 60))
        ph = 2 * np.pi * np.cumsum(f) / SR
        s = np.sin(ph) * np.exp(-t * 22) * np.minimum(t / 0.003, 1)
        i0 = int(i * 0.11 * SR)
        out[i0:i0 + len(t)] += s
    return _st(out / np.abs(out).max() * 0.45)


def pop():
    """Хук шыққанда: жұмсақ 'поп'."""
    t = _t(0.12)
    f = 180 + 500 * np.exp(-t * 50)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 35)
    return _st(s / np.abs(s).max() * 0.4)


def place(buf, clip, t0, gain=1.0):
    i = int(round(t0 * SR))
    if i < 0:
        clip, i = clip[-i:], 0
    j = min(len(buf), i + len(clip))
    buf[i:j] += clip[: j - i] * gain


def drop():
    """Суға төзімді: су тамшысы ('блоп' — жиілігі жылдам көтерілетін синус + жеңіл шашырау)."""
    t = _t(0.22)
    f = 500 + 1400 * (1 - np.exp(-t * 45))
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 28) * np.minimum(t / 0.002, 1)
    sp = _bp(rng.standard_normal(len(t)), 2500, 9000) * np.exp(-np.maximum(t - 0.03, 0) * 60) * (t > 0.03) * 0.25
    x = s + sp
    return _st(x / np.abs(x).max() * 0.45, 0.3)

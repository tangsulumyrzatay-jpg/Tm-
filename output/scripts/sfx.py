"""Synthesize a sound-effects track aligned to the EDL (whooshes on cuts, pops/dings on badges)."""
import sys, wave
import numpy as np
sys.path.insert(0, '/tmp/claude-0/s/058907017341/scratchpad/scripts')
from edl import VIDEO, EVENTS, TOTAL, SUBS

SR = 48000
rng = np.random.default_rng(11)
out = np.zeros((int((TOTAL + 2) * SR), 2))

def add(sig, at, g, pan=0.0):
    if sig.ndim == 1: sig = np.stack([sig * (1 - max(0, pan)), sig * (1 + min(0, pan))], 1)
    i = max(0, int(at * SR)); n = min(len(sig), len(out) - i)
    out[i:i + n] += g * sig[:n]

def lowpass(x, a):
    y = np.empty_like(x); acc = 0.0
    for i, v in enumerate(x): acc += a[i] * (v - acc); y[i] = acc
    return y

def whoosh(d=0.45, up=True):
    n = int(d * SR); t = np.linspace(0, 1, n)
    x = rng.standard_normal(n)
    sweep = (0.02 + 0.25 * t) if up else (0.27 - 0.25 * t)
    y = lowpass(x, sweep) - lowpass(x, sweep * 0.15)
    e = np.sin(np.pi * t) ** 2
    l = y * e * (1 - 0.6 * t); r = y * e * (0.4 + 0.6 * t)       # moves left -> right
    s = np.stack([l, r], 1); return s / np.abs(s).max()

def pop(f0=900, d=0.12):
    n = int(d * SR); t = np.arange(n) / SR
    f = f0 * np.exp(-t * 18) + 180
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 30)
    return s / np.abs(s).max()

def bell(f, d=1.2, bright=1.0):
    n = int(d * SR); t = np.arange(n) / SR
    s = sum(a * np.sin(2 * np.pi * f * m * t) * np.exp(-t * dk)
            for m, a, dk in ((1, 1, 3), (2.76, .5 * bright, 6), (5.4, .3 * bright, 10), (8.9, .15 * bright, 16)))
    s[:int(.002 * SR)] *= np.linspace(0, 1, int(.002 * SR))
    return s / np.abs(s).max()

def sparkle(d=1.4, n_notes=9, base=1568):
    s = np.zeros((int((d + 1) * SR), 2))
    scale = [1, 9/8, 5/4, 3/2, 5/3, 2, 9/4, 5/2, 3]
    for k in range(n_notes):
        at = int(k * d / n_notes * SR)
        b = bell(base * scale[k % len(scale)], 0.8, 0.6) * (0.55 + 0.45 * rng.random())
        pan = rng.uniform(-.7, .7)
        s[at:at + len(b), 0] += b * (1 - max(0, pan)); s[at:at + len(b), 1] += b * (1 + min(0, pan))
    return s / np.abs(s).max()

def cha_ching():
    a = bell(2093, 1.0); b = bell(2637, 1.4)
    s = np.zeros(int(1.6 * SR)); s[:len(a)] += .7 * a; s[int(.09 * SR):int(.09 * SR) + len(b)] += b
    sh = rng.standard_normal(int(.5 * SR)) * np.exp(-np.arange(int(.5 * SR)) / SR * 9)
    sh = np.diff(np.concatenate([[0], sh])); s[:len(sh)] += .25 * sh
    return s / np.abs(s).max()

def notify():
    a = bell(1318.5, .6, .4); b = bell(1760, .9, .4)
    s = np.zeros(int(1.1 * SR)); s[:len(a)] += a; s[int(.13 * SR):int(.13 * SR) + len(b)] += b
    return s / np.abs(s).max()

# intro / outro sparkle
add(sparkle(1.2), 0.0, 0.22)
add(sparkle(1.0, 7, 2093), TOTAL - 1.3, 0.18)
# whooshes on every cut
from edl import SECTIONS
body1_end = SECTIONS['body'][0] + 6.98
for k, t in enumerate((SECTIONS['body'][0], body1_end, SECTIONS['cta'][0])):   # only section transitions
    add(whoosh(0.5, k % 2 == 0), t - 0.1, 0.22)
# badges & keywords
a30 = EVENTS['badge30'][0]; add(pop(1100), a30, 0.35); add(cha_ching(), a30 + 0.05, 0.22)
add(pop(800), EVENTS['badge41'][0], 0.35)
for a, b, txt in SUBS:
    if 'ТЕГІН' in txt: add(bell(2349, 1.0), a, 0.17)
wa = EVENTS['whatsapp'][0]; add(pop(950), wa, 0.3); add(notify(), wa + 0.06, 0.2)

out = out[:int(TOTAL * SR)]
peak = np.abs(out).max()
if peak > 0.98: out *= 0.98 / peak
with wave.open(sys.argv[1], 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((out * 32767).astype('<i2').tobytes())
print('sfx ok', TOTAL)

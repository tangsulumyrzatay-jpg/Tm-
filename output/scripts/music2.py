"""Three-part upbeat Christmas music bed (public-domain melodies) fitted to the reel's sections.
hook: Carol of the Bells ostinato (fast, minor, building)
body: Jingle Bells (168 BPM, four-on-the-floor)
cta : We Wish You a Merry Christmas (finale)
"""
import sys, wave
import numpy as np
sys.path.insert(0, '/tmp/claude-0/s/058907017341/scratchpad/scripts')
from edl import SECTIONS, TOTAL

SR = 48000
rng = np.random.default_rng(5)
L = int((TOTAL + 2) * SR)
bus = {k: np.zeros(L) for k in ('mel', 'pad', 'bass', 'drum', 'fx')}

def hz(n):
    names = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
    b = names[n[0]]; i = 1
    if n[i] == '#': b += 1; i += 1
    elif n[i] == 'b': b -= 1; i += 1
    return 440 * 2 ** ((b + 12 * (int(n[i:]) + 1) - 69) / 12)

def add(k, sig, at, g, until=None):
    i = int(at * SR)
    if i >= L or i + len(sig) <= 0: return
    if i < 0: sig = sig[-i:]; i = 0
    n = min(len(sig), L - i)
    if until is not None: n = min(n, max(0, int(until * SR) - i))
    if n <= 0: return
    s = sig[:n].copy()
    f = min(n, int(0.01 * SR)); s[n - f:] *= np.linspace(1, 0, f) if until is not None and n < len(sig) else 1
    bus[k][i:i + n] += g * s

def env(n, a, d):
    t = np.arange(n) / SR; e = np.exp(-t / d)
    na = max(1, int(a * SR)); e[:na] *= np.linspace(0, 1, na); return e

def bell(f, dur, bright=1.0):
    n = int(dur * SR); t = np.arange(n) / SR
    mod = 2.0 * bright * np.exp(-t / .12) * np.sin(2 * np.pi * f * 3.5 * t)
    s = np.sin(2 * np.pi * f * t + mod) * env(n, .002, .45)
    s += .3 * np.sin(2 * np.pi * f * 2 * t) * env(n, .002, .2)
    return s

def pluck(f, dur, d=.18):
    n = int(dur * SR); t = np.arange(n) / SR
    s = np.sin(2 * np.pi * f * t) + .5 * np.sin(2 * np.pi * 2 * f * t) + .25 * np.sin(2 * np.pi * 3 * f * t)
    return s * env(n, .003, d)

def saw(f, dur, d=.25):
    n = int(dur * SR); t = np.arange(n) / SR
    s = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 9))
    return s * env(n, .005, d)

def pad(fs, dur):
    n = int(dur * SR); t = np.arange(n) / SR
    s = sum(np.sin(2 * np.pi * (f + dt) * t) + .3 * np.sin(2 * np.pi * 2 * (f + dt) * t) for f in fs for dt in (-.3, .3))
    e = np.minimum(1, t / .05) * np.clip((dur - t) / .1, 0, 1)
    return s * e / len(fs)

def kick():
    n = int(.35 * SR); t = np.arange(n) / SR
    f = 45 + 110 * np.exp(-t * 28)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9) + .3 * np.exp(-t * 300) * rng.standard_normal(n)

def hp_noise(n):
    x = rng.standard_normal(n); return np.diff(np.concatenate([[0], x]))

def hat(d=.05):
    n = int(d * SR); return hp_noise(n) * np.exp(-np.arange(n) / SR * 70) * .6

def clap():
    n = int(.25 * SR); t = np.arange(n) / SR; x = hp_noise(n) * .7 + rng.standard_normal(n) * .3
    e = np.exp(-t * 22)
    for off in (.0, .011, .022): e += .6 * np.exp(-np.clip(t - off, 0, None) * 140) * (t >= off)
    return x * e * .6

def jingle_hit(d=.2):
    n = int(d * SR); t = np.arange(n) / SR
    sh = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for f in (5200, 6400, 7700, 9100))
    return (.5 * hp_noise(n) + .15 * sh) * np.exp(-t * 20)

def crash(d=2.2):
    n = int(d * SR); t = np.arange(n) / SR
    return hp_noise(n) * np.exp(-t * 2.2) * .7

def riser(d):
    n = int(d * SR); t = np.linspace(0, 1, n)
    x = rng.standard_normal(n); y = np.empty(n); acc = 0
    a = .01 + .35 * t ** 2
    for i in range(n): acc += a[i] * (x[i] - acc); y[i] = acc
    tone = np.sin(2 * np.pi * np.cumsum(300 + 1500 * t ** 2) / SR) * .25
    return (y * 2 + tone) * t ** 1.5

h0, h1 = SECTIONS['hook']; b0, b1 = SECTIONS['body']; c0, c1 = SECTIONS['cta']

# ---------------- HOOK: Carol of the Bells, 3/4, 150 BPM, G minor
Q = 60 / 150; BAR = 3 * Q
osti = [('Bb4', 1), ('A4', .5), ('Bb4', .5), ('G4', 1)]
t, bar = h0, 0
while t < b0:
    for n, b in osti:
        add('mel', bell(hz(n), b * Q + .5), t, .30, until=b0 + .3)
        if bar >= 2: add('mel', bell(hz(n) * 2, b * Q + .3, .6), t, .10, until=b0 + .3)
        t += b * Q
    bt = h0 + bar * BAR
    add('pad', pad([hz('G3'), hz('Bb3'), hz('D4')], BAR), bt, .08, until=b0)
    for k in range(3):
        bb = bt + k * Q
        add('bass', pluck(hz('G2'), Q, .15), bb, .30, until=b0)
        if bar >= 1: add('drum', kick(), bb, .55 if k == 0 else .35, until=b0)
        add('drum', hat(), bb + Q / 2, .25, until=b0)
        if bar >= 3 and k == 1: add('drum', clap(), bb, .35, until=b0)
    bar += 1
rd = min(1.6, (b0 - h0) * .4)
add('fx', riser(rd), b0 - rd, .30)

# ---------------- BODY: Jingle Bells, 168 BPM, C major
Q = 60 / 168; BAR = 4 * Q
A = [('E5',1),('E5',1),('E5',2), ('E5',1),('E5',1),('E5',2), ('E5',1),('G5',1),('C5',1.5),('D5',.5), ('E5',4),
     ('F5',1),('F5',1),('F5',1.5),('F5',.5), ('F5',1),('E5',1),('E5',1),('E5',.5),('E5',.5)]
B1 = [('E5',1),('D5',1),('D5',1),('E5',1), ('D5',2),('G5',2)]
B2 = [('G5',1),('G5',1),('F5',1),('D5',1), ('C5',4)]
mel = A + B1 + A + B2
chords = ['C','C','C','C','F','C','D7','G7','C','C','C','C','F','C','G7','C']
CH = {'C': ['C4','E4','G4'], 'F': ['F3','A3','C4'], 'D7': ['D4','F#4','C4'], 'G7': ['G3','B3','F4']}
BASS = {'C': 'C2', 'F': 'F2', 'D7': 'D2', 'G7': 'G2'}
add('drum', crash(), b0, .45)
t = b0
while t < c0:
    for n, bt in mel:
        if t >= c0: break
        add('mel', bell(hz(n), bt * Q + .4), t, .30, until=c0 + .2)
        add('mel', saw(hz(n), bt * Q, .12), t, .045, until=c0)
        t += bt * Q
for k in range(64):
    bt = b0 + k * BAR
    if bt >= c0: break
    c = chords[k % 16]
    add('pad', pad([hz(x) for x in CH[c]], BAR), bt, .07, until=c0)
    for q in range(4):
        x = bt + q * Q
        add('drum', kick(), x, .55, until=c0)
        if q % 2 == 1: add('drum', clap(), x, .40, until=c0)
        add('drum', hat(), x + Q / 2, .30, until=c0)
        add('drum', jingle_hit(), x, .14, until=c0); add('drum', jingle_hit(.12), x + Q / 2, .22, until=c0)
        for e8 in (0, .5):   # octave bass on eighths
            add('bass', pluck(hz(BASS[c]) * (2 if e8 else 1), Q / 2, .1), x + e8 * Q, .32, until=c0)
rd = 1.0
add('fx', riser(rd), c0 - rd, .25)

# ---------------- CTA: We Wish You a Merry Christmas, 3/4, 168 BPM, G major (finale)
Q = 60 / 168; BAR = 3 * Q
ww = [('D4', 1), ('G4', 1), ('G4', .5), ('A4', .5), ('G4', .5), ('F#4', .5), ('E4', 1), ('E4', 1), ('E4', 1),
      ('A4', 1), ('A4', .5), ('B4', .5), ('A4', .5), ('G4', .5), ('F#4', 1), ('D4', 1), ('D4', 1),
      ('B4', 1), ('B4', .5), ('C5', .5), ('B4', .5), ('A4', .5), ('G4', 1), ('E4', 1)]
add('drum', crash(), c0, .40)
t = c0
for n, bt in ww:
    if t >= c1 - .2: break
    add('mel', bell(hz(n) * 2, bt * Q + .4), t, .30, until=c1 + 1)
    t += bt * Q
wch = ['G', 'C', 'A', 'D', 'B', 'E']
WCH = {'G': ['G3','B3','D4'], 'C': ['C4','E4','G4'], 'A': ['A3','C#4','E4'], 'D': ['D4','F#4','A4'], 'B': ['B3','D#4','F#4'], 'E': ['E3','G3','B3']}
k = 0
while c0 + k * BAR < c1:
    bt = c0 + k * BAR; c = wch[k % len(wch)]
    add('pad', pad([hz(x) for x in WCH[c]], BAR), bt, .07, until=c1)
    for q in range(3):
        x = bt + q * Q
        add('drum', kick(), x, .5 if q == 0 else .3, until=c1)
        if q > 0: add('drum', clap(), x, .30, until=c1)
        add('drum', jingle_hit(), x, .16, until=c1)
        add('bass', pluck(hz(WCH[c][0]) / 2, Q, .15), x, .3, until=c1)
    k += 1
# final hit
add('mel', bell(hz('G5'), 2.5), c1 - .05, .35); add('mel', bell(hz('D6'), 2.5), c1 - .05, .2)
add('pad', pad([hz('G3'), hz('B3'), hz('D4'), hz('G4')], 1.8), c1 - .05, .08)

mix = .9 * bus['mel'] + bus['pad'] + .9 * bus['bass'] + .8 * bus['drum'] + bus['fx']
Lc, Rc = mix.copy(), mix.copy()
for dl, g in ((.029, .22), (.047, .18), (.083, .13), (.12, .08)):
    d = int(dl * SR); Lc[d:] += g * mix[:-d]; d2 = int(d * 1.13); Rc[d2:] += g * mix[:-d2]
st = np.stack([Lc, Rc], 1)
st = np.tanh(st / np.abs(st).max() * 1.6) / np.tanh(1.6) * .9   # gentle glue/saturation
with wave.open(sys.argv[1], 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((st * 32767).astype('<i2').tobytes())
print('music sections', SECTIONS, 'len', len(st) / SR)

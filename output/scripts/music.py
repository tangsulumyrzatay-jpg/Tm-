"""Synthesize a festive instrumental of 'Jingle Bells' (public domain, 1857)."""
import sys, wave
import numpy as np

SR = 48000
BPM = 132
Q = 60 / BPM
rng = np.random.default_rng(7)

def hz(n):
    names = {'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}
    base = names[n[0]]; i = 1
    if n[i] == '#': base += 1; i += 1
    octv = int(n[i:])
    return 440 * 2 ** ((base + 12 * (octv + 1) - 69) / 12)

def env(n, a, d):
    t = np.arange(n) / SR
    e = np.exp(-t / d)
    na = max(1, int(a * SR)); e[:na] *= np.linspace(0, 1, na)
    return e

def bell(f, dur):
    n = int(dur * SR); t = np.arange(n) / SR
    # FM glockenspiel / celesta tone
    mod = 2.0 * np.exp(-t / 0.15) * np.sin(2 * np.pi * f * 3.5 * t)
    s = np.sin(2 * np.pi * f * t + mod) * env(n, 0.003, 0.55)
    s += 0.25 * np.sin(2 * np.pi * f * 2 * t) * env(n, 0.002, 0.25)
    s += 0.12 * np.sin(2 * np.pi * f * 4.07 * t) * env(n, 0.001, 0.08)
    return s

def pad(fs, dur):
    n = int(dur * SR); t = np.arange(n) / SR
    s = np.zeros(n)
    for f in fs:
        for det in (-0.25, 0.25):
            s += np.sin(2 * np.pi * (f + det) * t) + 0.3 * np.sin(2 * np.pi * 2 * (f + det) * t)
    e = np.minimum(1, t / 0.08) * np.minimum(1, (dur - t) / 0.15).clip(0)
    return s * e / len(fs)

def pluck(f, dur):
    n = int(dur * SR); t = np.arange(n) / SR
    s = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * 2 * f * t)
    return s * env(n, 0.004, 0.3)

def jingle(dur):
    n = int(dur * SR)
    x = rng.standard_normal(n)
    # crude highpass via differencing, shimmer via sum of high sines
    x = np.diff(np.concatenate([[0], x]))
    t = np.arange(n) / SR
    sh = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for f in (5200, 6400, 7700, 9100))
    return (0.6 * x + 0.15 * sh) * env(n, 0.002, 0.06)

# melody: (note, beats)
A = [('E5',1),('E5',1),('E5',2), ('E5',1),('E5',1),('E5',2),
     ('E5',1),('G5',1),('C5',1.5),('D5',.5), ('E5',4),
     ('F5',1),('F5',1),('F5',1.5),('F5',.5), ('F5',1),('E5',1),('E5',1),('E5',.5),('E5',.5)]
B1 = [('E5',1),('D5',1),('D5',1),('E5',1), ('D5',2),('G5',2)]
B2 = [('G5',1),('G5',1),('F5',1),('D5',1), ('C5',4)]
melody = A + B1 + A + B2
chords = ['C','C','C','C','F','C','D7','G7','C','C','C','C','F','C','G7','C']
CH = {'C':['C4','E4','G4'],'F':['F3','A3','C4'],'D7':['D4','F#4','C4'],'G7':['G3','B3','F4']}
BASS = {'C':'C3','F':'F2','D7':'D3','G7':'G2'}

reps = int(sys.argv[2]) if len(sys.argv) > 2 else 1
bars = 16
total = bars * 4 * Q * reps + 3
out = np.zeros(int(total * SR) + SR)

def add(sig, at, g):
    i = int(at * SR); out[i:i + len(sig)] += g * sig[:len(out) - i]

for r in range(reps):
    off = r * bars * 4 * Q
    t = off
    for n, b in melody:
        add(bell(hz(n), b * Q + 0.6), t, 0.32)
        add(bell(hz(n) * 2, b * Q + 0.3), t, 0.05)
        t += b * Q
    for k, c in enumerate(chords):
        bt = off + k * 4 * Q
        add(pad([hz(x) for x in CH[c]], 4 * Q), bt, 0.07)
        for beat in range(4):
            note = BASS[c] if beat % 2 == 0 else CH[c][2].replace('4', '3').replace('3', '3')
            add(pluck(hz(BASS[c]) * (1 if beat % 2 == 0 else 1.5), Q), bt + beat * Q, 0.22)
    for e8 in range(bars * 8):
        acc = 1.0 if e8 % 2 == 1 else 0.55
        add(jingle(0.25), off + e8 * Q / 2, 0.09 * acc)

# simple stereo reverb-ish widening
L = out.copy(); R = out.copy()
for dl, g in ((0.031, .25), (0.047, .2), (0.089, .15), (0.13, .1)):
    d = int(dl * SR)
    L[d:] += g * out[:-d]
    R[int(d * 1.13):] += g * out[:-int(d * 1.13)]
st = np.stack([L, R], 1)
st /= np.abs(st).max() / 0.89
with wave.open(sys.argv[1], 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((st * 32767).astype('<i2').tobytes())
print('seconds', len(st) / SR)

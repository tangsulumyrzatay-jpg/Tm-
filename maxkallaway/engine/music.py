# Жұмсақ жаңажылдық фон музыкасы (синтез, авторлық құқықсыз): челеста-арпеджио, пэд, бас, сылдырмақ.
import numpy as np
SR = 48000
def note(n): return 440 * 2 ** ((n - 69) / 12)
def env(n, a, r):
    e = np.ones(n); ai = int(a*SR); ri = int(r*SR)
    if ai: e[:ai] = np.linspace(0, 1, ai)
    if ri: e[-ri:] *= np.linspace(1, 0, ri)
    return e
def bell(f, dur, vel):
    t = np.arange(int(dur*SR)) / SR
    I = 2.2 * np.exp(-t*6)
    s = np.sin(2*np.pi*f*t + I*np.sin(2*np.pi*f*3.5*t)) * np.exp(-t*3.2) + 0.25*np.sin(2*np.pi*2*f*t)*np.exp(-t*6)
    return s * vel * env(len(t), 0.003, 0.05)
def pad(fs, dur):
    t = np.arange(int(dur*SR)) / SR; s = np.zeros_like(t)
    for f in fs:
        for d in (-0.12, 0, 0.12):
            s += np.sin(2*np.pi*(f*(1+d/100))*t + np.random.rand()*6) + 0.18*np.sin(2*np.pi*2*f*t)
    return s / (len(fs)*3) * env(len(t), 0.6, 0.8)
def make(dur, bpm=100, seed=7):
    rng = np.random.default_rng(seed); np.random.seed(seed)
    beat = 60/bpm; bar = beat*4
    prog = [(60, [60, 64, 67, 71]), (57, [57, 60, 64, 67]), (53, [53, 57, 60, 64]), (55, [55, 59, 62, 67])]  # Cmaj7 Am7 Fmaj7 G
    n = int((dur+3)*SR); out = {k: np.zeros(n) for k in ('bell', 'pad', 'bass', 'jingle')}
    def add(k, sig, t):
        i = max(0, int(t*SR)); j = min(n, i+len(sig))
        if j > i: out[k][i:j] += sig[:j-i]
    b = 0; t = 0.0
    arp = [0, 2, 1, 3, 2, 1, 3, 2]
    while t < dur + bar:
        root, ch = prog[b % 4]
        add('pad', pad([note(x) for x in ch], bar + 0.8), t)
        for q in (0, 2):
            bs = np.sin(2*np.pi*note(root-24)*np.arange(int(beat*1.8*SR))/SR) * np.exp(-np.arange(int(beat*1.8*SR))/SR*2.5)
            add('bass', bs * env(len(bs), 0.01, 0.1), t + q*beat)
        for e in range(8):
            if b == 0 and e < 2: continue
            nn = ch[arp[e]] + 12 + (12 if e in (3, 6) else 0)
            add('bell', bell(note(nn), 1.6, 0.55 + 0.25*rng.random()), t + e*beat/2 + rng.normal(0, 0.004))
        for s16 in range(16):
            L = int(0.06*SR); nz = rng.standard_normal(L)
            nz = np.diff(np.diff(nz, prepend=0), prepend=0)   # жоғары жиілік
            acc = 1.0 if s16 % 4 == 2 else 0.45
            add('jingle', nz * np.exp(-np.arange(L)/SR*55) * acc * (0.9 + 0.2*rng.random()), t + s16*beat/4)
        t += bar; b += 1
    mix = 0.30*out['bell'] + 0.55*out['pad'] + 0.35*out['bass'] + 0.035*out['jingle']
    mix = mix[:int(dur*SR)]
    fo = int(2.0*SR); mix[-fo:] *= np.linspace(1, 0, fo) ** 1.5
    fi = int(0.25*SR); mix[:fi] *= np.linspace(0, 1, fi)
    return mix / np.abs(mix).max() * 0.5

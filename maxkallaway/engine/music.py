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

# ───────── v3: 3 бөлімді микс (конкурс груві → Jingle Bells → Deck the Halls), бөлім шекарасы монтажбен бір такт ─────────
# Әуендер — public domain (J. Pierpont 1857; уэльс халық әуені), аранжировка мен дыбыс синтезі осы жерде.
from scipy.signal import butter, sosfilt
def _kick():
    t = np.arange(int(0.3*SR))/SR; f = 48 + 110*np.exp(-t*30)
    return np.sin(2*np.pi*np.cumsum(f)/SR) * np.exp(-t*9)
def _clap(rng):
    L = int(0.16*SR); s = np.zeros(L); bp = butter(2, [900, 2600], 'bp', fs=SR, output='sos')
    for d in (0, 0.011, 0.022):
        i = int(d*SR); n = rng.standard_normal(L-i); s[i:] += sosfilt(bp, n) * np.exp(-np.arange(L-i)/SR*(60 if d < 0.02 else 22))
    return s
def _hat(rng):
    L = int(0.045*SR); return sosfilt(butter(2, 8000, 'hp', fs=SR, output='sos'), rng.standard_normal(L)) * np.exp(-np.arange(L)/SR*90)
def _epiano(f, dur):
    t = np.arange(int(dur*SR))/SR
    return (np.sin(2*np.pi*f*t + 1.1*np.exp(-t*5)*np.sin(2*np.pi*f*t)) * np.exp(-t*3.5)) * env(len(t), 0.004, 0.08)
def _bass(f, dur):
    t = np.arange(int(dur*SR))/SR
    return (np.sin(2*np.pi*f*t) + 0.3*np.sin(2*np.pi*2*f*t)) * np.exp(-t*2.2) * env(len(t), 0.005, 0.06)
CH = dict(C=[60, 64, 67], Am=[57, 60, 64], F=[53, 57, 60], G=[55, 59, 62], G7=[55, 59, 65], Dm=[50, 53, 57])
ROOT = dict(C=48, Am=45, F=41, G=43, G7=43, Dm=38)
JINGLE = [[(0,76,1),(1,76,1),(2,76,2)], [(0,76,1),(1,76,1),(2,76,2)], [(0,76,1),(1,79,1),(2,72,1.5),(3.5,74,.5)], [(0,76,4)],
          [(0,77,1),(1,77,1),(2,77,1.5),(3.5,77,.5)]]
DECK = [[(0,79,1.5),(1.5,77,.5),(2,76,1),(3,74,1)], [(0,72,1),(1,74,1),(2,76,1),(3,72,1)],
        [(0,74,.5),(.5,76,.5),(1,77,.5),(1.5,74,.5),(2,76,1.5),(3.5,74,.5)], [(0,72,1),(1,71,1),(2,72,2)]]
def make_v3(dur, a_end, b_end, seed=11):
    rng = np.random.default_rng(seed); np.random.seed(seed)
    bars_a = 5; bar = a_end / bars_a; beat = bar / 4
    bars_b = max(1, round((b_end - a_end) / bar)); b_t = a_end + bars_b * bar
    n = int((dur + 4) * SR); T = {k: np.zeros(n) for k in ('drum', 'bass', 'keys', 'lead', 'pad', 'jing')}
    def add(k, sig, t, g=1.0):
        i = max(0, int(t*SR)); j = min(n, i+len(sig))
        if j > i: T[k][i:j] += sig[:j-i] * g
    kick, hat = _kick(), _hat(rng)
    plan = []
    for b in range(bars_a): plan.append(('A', ['C', 'Am', 'F', 'G', 'C'][b % 5], b))
    for b in range(bars_b): plan.append(('B', ['C', 'C', 'C', 'C', 'F', 'F', 'C'][min(b, 6)], b))
    nc = int(np.ceil((dur - b_t) / bar)) + 1
    for b in range(nc): plan.append(('C', ['C', 'C', 'G7', 'C'][b] if b < 4 else 'C', b))
    t = 0.0
    for sec, ch, b in plan:
        last_c = sec == 'C' and b >= 4
        # барабан
        if not last_c:
            for q in range(4):
                if sec != 'B' or q in (0, 2): add('drum', kick, t + q*beat, 0.9 if sec == 'A' else 0.7)
                if q in (1, 3): add('drum', _clap(rng), t + q*beat, 0.35 if sec == 'A' else 0.25)
                add('drum', hat, t + (q + 0.5)*beat, 0.18)
        elif b == 4: add('drum', kick, t, 0.8)
        # бас
        if not last_c:
            for q in (0, 1.5, 2, 3.5) if sec == 'A' else (0, 2):
                add('bass', _bass(note(ROOT[ch] + (12 if q in (1.5, 3.5) else 0)), beat*1.4), t + q*beat, 0.8)
        else: add('bass', _bass(note(ROOT['C']), bar*2.5), t, 0.8) if b == 4 else None
        # клавиш / стаб
        stabs = (0, 1.5, 3) if sec == 'A' else (0, 2)
        for q in stabs if not last_c else (0,):
            if last_c and b > 4: break
            for m in CH[ch]: add('keys', _epiano(note(m + 12), beat*(1.2 if not last_c else 8)), t + q*beat, 0.33)
        add('pad', pad([note(m) for m in CH[ch]], bar + 0.8), t, 1.0)
        # әуен
        mel = JINGLE[b] if sec == 'B' and b < len(JINGLE) else DECK[b] if sec == 'C' and b < len(DECK) else []
        for off, m, d in mel:
            add('lead', bell(note(m), max(0.5, d*beat + 0.6), 0.9), t + off*beat)
            add('lead', bell(note(m + 12), 0.5, 0.25), t + off*beat)
        if sec == 'A':
            for e in range(8): add('lead', bell(note(CH[ch][e % 3] + 24), 0.9, 0.25 + 0.1*rng.random()), t + e*beat/2)
        # сылдырмақ
        if not last_c or b == 4:
            for s16 in range(16 if not last_c else 4):
                L = int(0.06*SR); nz = np.diff(np.diff(rng.standard_normal(L), prepend=0), prepend=0)
                acc = 1.0 if s16 % 4 == 2 else 0.45
                add('jing', nz*np.exp(-np.arange(L)/SR*55)*acc, t + s16*beat/4, 1.3 if sec == 'B' else 1.0)
        t += bar
    mix = 0.55*T['drum'] + 0.45*T['bass'] + 0.35*T['keys'] + 0.42*T['lead'] + 0.30*T['pad'] + 0.05*T['jing']
    mix = mix[:int(dur*SR)]
    fo = int(1.6*SR); mix[-fo:] *= np.linspace(1, 0, fo) ** 1.5
    fi = int(0.05*SR); mix[:fi] *= np.linspace(0, 1, fi)
    return mix / np.abs(mix).max() * 0.6, dict(bpm=round(60/beat, 1), bar=bar, b_t=b_t)

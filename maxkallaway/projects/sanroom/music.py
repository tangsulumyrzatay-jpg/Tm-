"""Акцияға арналған энергиялы фон музыкасы (өзіміз синтездейміз, авторлық құқық жоқ).
124 BPM, C–G–Am–F, kick/clap/hat + bass + supersaw аккорд + pluck арпеджио, sidechain pumping.
Қолдану: python3 music.py out.wav [ұзақтығы_сек]
"""
import sys
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

SR = 48000
BPM = 124
BEAT = 60 / BPM
BAR = 4 * BEAT
rng = np.random.default_rng(7)


def midi(n):
    return 440 * 2 ** ((n - 69) / 12)


def lp(x, fc, order=2):
    return sosfilt(butter(order, fc, 'low', fs=SR, output='sos'), x)


def hp(x, fc, order=2):
    return sosfilt(butter(order, fc, 'high', fs=SR, output='sos'), x)


def env(n, a=0.005, d=0.2):
    t = np.arange(n) / SR
    e = np.minimum(t / a, 1) * np.exp(-t / d)
    return e


def saw(f, n, phase=0.0):
    t = np.arange(n) / SR
    return 2 * ((f * t + phase) % 1) - 1


def kick(n=int(0.35 * SR)):
    t = np.arange(n) / SR
    f = 45 + 110 * np.exp(-t * 30)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t * 9) + 0.3 * np.sin(ph) * np.exp(-t * 40)


def clap(n=int(0.25 * SR)):
    x = rng.standard_normal(n)
    x = hp(lp(x, 4000), 900)
    e = env(n, 0.002, 0.07)
    return x * e * 0.6


def hat(n=int(0.06 * SR)):
    return hp(rng.standard_normal(n), 7000, 4) * env(n, 0.001, 0.015) * 0.35


def place(buf, s, t0):
    i = int(t0 * SR)
    if i >= len(buf):
        return
    j = min(len(buf), i + len(s))
    buf[i:j] += s[: j - i]


def main(out, dur):
    n = int(dur * SR)
    drums = np.zeros(n)
    bass = np.zeros(n)
    pads = np.zeros(n)
    arp = np.zeros(n)
    # C G Am F  (root midi, chord notes)
    prog = [(36, [60, 64, 67, 72]), (43, [59, 62, 67, 71]), (45, [60, 64, 69, 72]), (41, [60, 65, 69, 72])]
    K, C, H = kick(), clap(), hat()
    nbars = int(np.ceil(dur / BAR))
    for b in range(nbars):
        t0 = b * BAR
        root, notes = prog[b % 4]
        intro = b == 0
        for q in range(4):
            tb = t0 + q * BEAT
            if not intro:
                place(drums, K, tb)
            if q in (1, 3):
                place(drums, C, tb)
            place(drums, H, tb + BEAT / 2)
            if not intro:
                place(drums, H * 0.5, tb + BEAT * 0.75)
            # bass: offbeat 8ths
            for e8 in (0.5,):
                ln = int(BEAT * 0.45 * SR)
                s = saw(midi(root), ln) + 0.5 * saw(midi(root + 12), ln)
                s = lp(s, 500) * env(ln, 0.003, 0.18)
                place(bass, s * (0.0 if intro else 0.55), tb + e8 * BEAT)
        # pad stab chord: whole bar, detuned saws
        ln = int(BAR * SR)
        ch = np.zeros(ln)
        for nt in notes:
            for det in (-0.12, 0.0, 0.12):
                ch += saw(midi(nt + det), ln, rng.random())
        ch = lp(ch / 12, 1800 if not intro else 700)
        place(pads, ch * 0.35, t0)
        # pluck arpeggio 16ths
        pat = [0, 2, 1, 3, 2, 1, 3, 2]
        for k in range(16):
            nt = notes[pat[k % 8]] + 12
            ln2 = int(BEAT / 4 * SR * 1.5)
            s = saw(midi(nt), ln2) * 0.6 + np.sin(2 * np.pi * midi(nt) * np.arange(ln2) / SR)
            s = lp(s, 3500) * env(ln2, 0.002, 0.06)
            place(arp, s * 0.18, t0 + k * BEAT / 4)
    # sidechain pumping on pads/bass/arp
    t = np.arange(n) / SR
    ph = (t % BEAT) / BEAT
    pump = 0.35 + 0.65 * np.minimum(ph / 0.45, 1) ** 1.5
    music = drums * 0.9 + (bass + pads + arp) * pump
    # stereo width: delay the arp/pads slightly on right channel
    d = int(0.012 * SR)
    wide = np.roll((pads + arp) * pump, d) * 0.15
    L = music + wide
    R = music - wide
    st = np.stack([L, R], 1)
    # fade in/out
    fi, fo = int(0.3 * SR), int(1.5 * SR)
    st[:fi] *= np.linspace(0, 1, fi)[:, None]
    st[-fo:] *= np.linspace(1, 0, fo)[:, None]
    st /= np.max(np.abs(st)) * 1.12
    sf.write(out, st.astype(np.float32), SR)


if __name__ == '__main__':
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 45)

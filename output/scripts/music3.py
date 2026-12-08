"""Music bed v3 (faster, 172-176 BPM, dance groove). Public-domain melodies:
hook: God Rest Ye Merry Gentlemen (E minor, punchy)
body: Deck the Halls (C major, four-on-the-floor, offbeat bass, 16th sleigh bells, pumping pad)
cta : Jingle Bells chorus + final hit
"""
import sys
src = open('/tmp/claude-0/s/058907017341/scratchpad/scripts/music2.py').read()
exec(src.split("h0, h1 = SECTIONS")[0])          # reuse instruments, buses, add(), hz()
import numpy as np, wave

h0, h1 = SECTIONS['hook']; b0, b1 = SECTIONS['body']; c0, c1 = SECTIONS['cta']

def pump(n, q):
    t = (np.arange(n) / SR) % q
    return 0.35 + 0.65 * np.clip(t / (q * 0.45), 0, 1) ** 0.7

def groove(t0, t1, Q, chords, chd, bass, beats=4, intensity=1.0, start_bar=0):
    BAR = beats * Q; k = 0
    while t0 + k * BAR < t1:
        bt = t0 + k * BAR; c = chords[(k + start_bar) % len(chords)]
        p = pad([hz(x) for x in chd[c]], BAR); p *= pump(len(p), Q)
        add('pad', p, bt, .09, until=t1)
        for q in range(beats):
            x = bt + q * Q
            add('drum', kick(), x, .60, until=t1)
            if q % 2 == 1: add('drum', clap(), x, .42 * intensity, until=t1)
            add('drum', hat(.09), x + Q / 2, .38 * intensity, until=t1)          # open-ish offbeat hat
            for s16 in range(4):
                add('drum', jingle_hit(.08), x + s16 * Q / 4, (.16 if s16 % 2 else .08) * intensity, until=t1)
            add('bass', pluck(hz(bass[c]), Q / 2, .09), x + Q / 2, .42, until=t1)  # offbeat bass
            add('bass', pluck(hz(bass[c]) * 2, Q / 4, .05), x + 3 * Q / 4, .14, until=t1)
        k += 1

def melody(notes, t0, t1, Q, oct_mul=1.0, g=.32, lead=.05):
    t = t0
    for n, b in notes:
        if t >= t1 - 0.05: break
        add('mel', bell(hz(n) * oct_mul, b * Q + .35), t, g, until=t1 + .25)
        add('mel', saw(hz(n) * oct_mul / 2, b * Q, .10), t, lead, until=t1)
        t += b * Q
    return t

# ---------------- HOOK: God Rest Ye Merry Gentlemen, 172 BPM, E minor
Q = 60 / 172
gr = [('E5', 1), ('E5', 1), ('B5', 1), ('B5', 1), ('A5', 1), ('G5', 1), ('F#5', 1), ('E5', 1), ('D5', 1),
      ('E5', 1), ('F#5', 1), ('G5', 1), ('A5', 1), ('B5', 3),
      ('E5', 1), ('E5', 1), ('B5', 1), ('B5', 1), ('A5', 1), ('G5', 1), ('F#5', 1), ('E5', 1), ('D5', 1)]
GCH = {'Em': ['E4', 'G4', 'B4'], 'D': ['D4', 'F#4', 'A4'], 'C': ['C4', 'E4', 'G4'], 'B': ['B3', 'D#4', 'F#4']}
GB = {'Em': 'E2', 'D': 'D2', 'C': 'C2', 'B': 'B1'}
# first bar: stabs only (impact intro), then full groove
for k in range(4):
    add('pad', pad([hz(x) for x in GCH['Em']], .18), h0 + k * Q, .16)
    add('drum', kick(), h0 + k * Q, .6)
add('drum', crash(1.5), h0, .35)
groove(h0 + 4 * Q, b0, Q, ['Em', 'D', 'C', 'B'], GCH, GB, intensity=.9)
melody(gr, h0, b0, Q)
rd = 1.2; add('fx', riser(rd), b0 - rd, .32)
# drum fill into body
for s in range(4): add('drum', clap(), b0 - Q + s * Q / 4, .25 + .08 * s)

# ---------------- BODY: Deck the Halls, 176 BPM, C major
Q = 60 / 176
line1 = [('G5', 1.5), ('F5', .5), ('E5', 1), ('D5', 1), ('C5', 1), ('D5', 1), ('E5', 1), ('C5', 1),
         ('D5', .5), ('E5', .5), ('F5', .5), ('D5', .5), ('E5', 1.5), ('D5', .5), ('C5', 1), ('B4', 1), ('C5', 2)]
line3 = [('D5', 1.5), ('E5', .5), ('F5', 1), ('D5', 1), ('E5', 1.5), ('F5', .5), ('G5', 1), ('D5', 1),
         ('E5', .5), ('F#5', .5), ('G5', 1), ('A5', .5), ('B5', .5), ('C6', 1), ('B5', 1), ('A5', 1), ('G5', 2)]
line4 = [('G5', 1.5), ('F5', .5), ('E5', 1), ('D5', 1), ('C5', 1), ('D5', 1), ('E5', 1), ('C5', 1),
         ('A5', .5), ('A5', .5), ('A5', .5), ('A5', .5), ('G5', 1.5), ('F5', .5), ('E5', 1), ('D5', 1), ('C5', 2)]
deck = line1 + line1 + line3 + line4
DCH = {'C': ['C4', 'E4', 'G4'], 'G': ['G3', 'B3', 'D4'], 'F': ['F3', 'A3', 'C4'], 'D': ['D4', 'F#4', 'A4'], 'G7': ['G3', 'B3', 'F4']}
DB = {'C': 'C2', 'G': 'G1', 'F': 'F1', 'D': 'D2', 'G7': 'G1'}
dch = ['C', 'C', 'G7', 'C', 'C', 'C', 'G7', 'C', 'G', 'G', 'D', 'G', 'C', 'F', 'G7', 'C']
add('drum', crash(), b0, .45)
groove(b0, c0, Q, dch, DCH, DB, intensity=1.0)
melody(deck, b0, c0, Q)
rd = 0.9; add('fx', riser(rd), c0 - rd, .28)

# ---------------- CTA: Jingle Bells chorus, 176 BPM, big finish
jb = [('E5', 1), ('E5', 1), ('E5', 2), ('E5', 1), ('E5', 1), ('E5', 2), ('E5', 1), ('G5', 1), ('C5', 1.5), ('D5', .5), ('E5', 4)]
add('drum', crash(), c0, .42)
groove(c0, c1 - .05, Q, ['C', 'C', 'F', 'C'], DCH, DB, intensity=1.0)
melody(jb, c0, c1 - .05, Q, g=.34)
add('mel', bell(hz('C6'), 2.5), c1 - .05, .35); add('mel', bell(hz('G5'), 2.5), c1 - .05, .25)
add('pad', pad([hz('C4'), hz('E4'), hz('G4'), hz('C5')], 1.6), c1 - .05, .12)
add('drum', crash(2), c1 - .05, .35); add('drum', kick(), c1 - .05, .6)

mix = .9 * bus['mel'] + bus['pad'] + .9 * bus['bass'] + .8 * bus['drum'] + bus['fx']
Lc, Rc = mix.copy(), mix.copy()
for dl, g in ((.029, .2), (.047, .16), (.083, .11), (.12, .07)):
    d = int(dl * SR); Lc[d:] += g * mix[:-d]; d2 = int(d * 1.13); Rc[d2:] += g * mix[:-d2]
st = np.stack([Lc, Rc], 1)
st = np.tanh(st / np.abs(st).max() * 1.8) / np.tanh(1.8) * .9
with wave.open(sys.argv[1], 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((st * 32767).astype('<i2').tobytes())
print('ok', SECTIONS, len(st) / SR)

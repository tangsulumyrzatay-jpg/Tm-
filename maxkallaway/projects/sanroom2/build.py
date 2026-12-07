"""SANROOM акция креативі: H×B×C комбинацияларын рендерлеу.

Қадамдар:
  python3 build.py prep      # дыбысты тазалау, кесу, Whisper сөз уақыттары, субтитр/хук превью
  python3 build.py render H1_B1_C1
"""
import json
import math
import os
import re
import subprocess
import sys
from difflib import SequenceMatcher

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = f'{ROOT}/src'
B = f'{ROOT}/build'
OUT = f'{ROOT}/out'
FONTS = f'{B}/fonts'
FPS = 30
W, H = 1080, 1920
SAFE = dict(x0=96, x1=984, y0=232, y1=1393)
TR = 0.4                      # ауысу ұзақтығы
HOOK_STRIP = (356, 462)       # хук жолағы: логотип (232–348) пен спикердің басы (≥ ~480) арасы
VOICE_GAIN = 2.7              # громкость 270%
SFX_GAIN = 0.55               # дыбыс эффектілері
SUB_DELAY = 0.10              # субтитр сөзден +0,1 с кейін

# ---------------------------------------------------------------- контент
CLIPS = {
    'H1': dict(src='IMG_1663', rng=(0.85, 5.75),
               text='Достар, SANROOM-ға жаңа тумбалар келді. '
                    'Бұл бізде Эльза, Элина және де Белла тумбалары.',
               # (шекара, зум): шекара = уақыт немесе сөз; сөйлем бойынша тұрақты зум, таза кесумен
               zoom=[(0.0, 1.0), ('бұл', 1.2)],
               zoom_cy=0.0,      # 1,2x кадр жоғарыдан қиылады: бас төмен түседі, хукқа орын қалады
               # хук фразалары кезек-кезек ауысады; анкер сөз айтылған соң (+0,1 с) шығады
               hook=[('ЖАҢА ТУМБАЛАР', 'w', None), ('ЭЛЬЗА • ЭЛИНА • БЕЛЛА', 'y', 'эльза'),
                     ('80 / 100 СМ', 'red', 'тумбалары')],
               hook_hold=2.4),   # соңғы фраза ауысудан кейін де 2,4 с тұрады (B-roll үстінде)
    'B1': dict(src='IMG_1676', rng=(0.40, 21.75),
               text='Барлығының 80 және 100-дік размерлері бар. '
                    'Пеналымен бірге полный комплект болып келеді. '
                    'Материалы крашенный МДФ, итальяндық краскамен боялған, суға және де ылғалға төзімді. '
                    'Подвесной варианттары да бар. '
                    'Бөлмелеріңіздің размеріне, интерьеріне қарай өзіңізге ұнаған модельді таңдай аласыз. '
                    'Сондықтан келіңіздер, новинкаларымызды өз көздеріңізбен көріп, сапасын бағалаңыздар.',
               # 'IMG_xxxx@t' = клиптің t секундынан бастап
               broll=[('Барлығының', ['IMG_1664', 'IMG_1669']),
                      ('Пеналымен', ['IMG_1665', 'IMG_1674']),
                      ('Материалы', ['IMG_1667', 'IMG_1666']),
                      ('суға', ['IMG_1672']),
                      ('Подвесной', ['IMG_1673']),
                      ('Бөлмелеріңіздің', ['IMG_1670', 'IMG_1671', 'IMG_1677']),
                      ('новинкаларымызды', ['IMG_1674@2.0', 'IMG_1665@1.6'])]),
    'C1': dict(src='IMG_1675', rng=(1.10, 3.38),
               keep_tail=True,      # «жазыңыз» соңы кесілмейді
               denoise_mix=0.6,
               text='Толық ақпарат алу үшін WhatsApp-қа жазыңыз!',
               zoom=[(0.0, 1.0)], tail=0.6),
}
# дыбыс эффектілері: (сөз, эффект)
SFX_RULES = [('суға', 'drop'), ('ылғалға', 'drop'), ('whatsapp', 'notify')]


def sh(cmd, **kw):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)
    if r.returncode:
        print(r.stderr[-3000:])
        raise SystemExit(f'FAILED: {cmd if isinstance(cmd, str) else " ".join(cmd)}'[:500])
    return r


def snap(t, up=False):
    return (math.ceil(t * FPS - 1e-6) if up else math.floor(t * FPS + 1e-6)) / FPS


def dur(path):
    return float(sh(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path]).stdout)


# ---------------------------------------------------------------- дыбыс
DENOISE = 'highpass=f=80,arnndn=m={m}:mix=0.85,afftdn=nf=-30:nr=10,lowpass=f=12000'


def clean_source(name, mix=0.85):
    out = f'{B}/{name}_clean{"" if mix == 0.85 else f"_m{mix}"}.wav'
    if not os.path.exists(out):
        sh(['ffmpeg', '-v', 'error', '-y', '-i', f'{SRC}/{name}.MOV', '-vn', '-ac', '1', '-ar', '48000',
            '-af', DENOISE.format(m=f'{B}/sh.rnnn').replace('mix=0.85', f'mix={mix}'), out])
    return out


def speech_regions(wav, lo, hi, thr_db=-38, min_sil=0.18, pad=0.06):
    """Үнсіздікті алып тастап, сөйлеу аймақтарын қайтарады (кадрға тураланған)."""
    r = sh(['ffmpeg', '-i', wav, '-af', f'silencedetect=n={thr_db}dB:d={min_sil}', '-f', 'null', '-'])
    ev = re.findall(r'silence_(start|end): ([0-9.]+)', r.stderr)
    sil, cur = [], None
    for k, v in ev:
        if k == 'start':
            cur = float(v)
        else:
            sil.append((cur, float(v)))
            cur = None
    if cur is not None:
        sil.append((cur, 1e9))
    regs, t = [], lo
    for s, e in sil:
        if s > t:
            regs.append((t, min(s, hi)))
        t = max(t, e)
    if t < hi:
        regs.append((t, hi))
    regs = [(max(lo, a - pad), min(hi, b + pad)) for a, b in regs if b - a > 0.08 and a < hi and b > lo]
    # жақын аймақтарды біріктіру
    merged = []
    for a, b in regs:
        if merged and a - merged[-1][1] < 0.05:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    # ыңылдау: өте қысқа (<0.22 с) бөлек дыбыстар алынады
    merged = [(a, b) for a, b in merged if b - a >= 0.22]
    return [(snap(a), snap(b, up=True)) for a, b in merged]


def cut_audio(wav, regs, out):
    a, sr = sf.read(wav, dtype='float32')
    f = int(0.006 * sr)
    pieces = []
    for s, e in regs:
        p = a[int(round(s * sr)):int(round(e * sr))].copy()
        ramp = np.linspace(0, 1, f, dtype=np.float32)
        p[:f] *= ramp
        p[-f:] *= ramp[::-1]
        pieces.append(p)
    y = np.concatenate(pieces)
    sf.write(out, y, sr)
    return len(y) / sr


def snap_to_onsets(wav, words, thr_db=-42, min_dip=0.03, look=0.25, mid=0.10):
    """Сөздің бағаланған басы сегменттің ортасына түсіп, жақын арада (look) үзілістен кейін жаңа сегмент
    басталса — басын сол onset-ке жылжытамыз (тек кешірек жаққа: сөз ерте шықпайды)."""
    a, sr = sf.read(wav, dtype='float32')
    hop = 0.01
    n = int(len(a) / (sr * hop))
    fr = a[:n * int(sr * hop)].reshape(n, -1)
    v = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9) > thr_db
    onsets, seg_start = [], []
    k = 0
    while k < n:
        if v[k] and (k == 0 or not v[k - 1]):
            gap = 0
            j = k - 1
            while j >= 0 and not v[j]:
                gap += 1
                j -= 1
            if gap * hop >= min_dip or k == 0:
                onsets.append(k * hop)
        k += 1
    last = -1
    for w in words:
        s = w['s']
        prev_on = max([o for o in onsets if o <= s], default=None)
        nxt = [o for o in onsets if s < o <= s + look]
        if prev_on is not None and s - prev_on > mid and nxt:
            print(f'      onset: {w["w"]} {s:.2f} -> {nxt[0]:.2f}')
            s = nxt[0]
        s = max(s, last + 0.06)
        w['s'] = round(s, 3)
        last = s


def boost_tail(wav, t0, gain, ramp=0.03):
    a, sr = sf.read(wav, dtype='float32')
    g = np.ones(len(a), np.float32)
    i = int(t0 * sr)
    r = int(ramp * sr)
    g[i:i + r] = np.linspace(1, gain, r)
    g[i + r:] = gain
    sf.write(wav, np.clip(a * g, -1, 1), sr)


# ---------------------------------------------------------------- Whisper + туралау
_model = None


def whisper_words(wav):
    global _model
    from faster_whisper import WhisperModel
    if _model is None:
        _model = WhisperModel('large-v3', device='cpu', compute_type='int8', cpu_threads=4)
    a, sr = sf.read(wav, dtype='float32')
    if sr != 16000:
        from scipy.signal import resample_poly
        a = resample_poly(a, 16000, sr).astype(np.float32)
    segs, _ = _model.transcribe(a, language='kk', word_timestamps=True, beam_size=5,
                                vad_filter=True, vad_parameters=dict(min_silence_duration_ms=150))
    return [dict(w=w.word.strip(), s=w.start, e=w.end) for s in segs for w in s.words]


def norm(s):
    return re.sub(r'[^0-9a-zа-яёәғқңөұүһі]', '', s.lower())


def align(text, ww, total, onsets):
    """Бекітілген мәтін сөздеріне Whisper уақытын таратады (әріп деңгейінде туралау)."""
    words = text.split()
    wc, wt = [], []          # whisper әріптері және әр әріптің уақыты
    for w in ww:
        n = norm(w['w'])
        for i, ch in enumerate(n):
            wc.append(ch)
            wt.append(w['s'] + (w['e'] - w['s']) * i / max(1, len(n)))
    cc, owner = [], []
    for k, w in enumerate(words):
        for ch in norm(SPOKEN.get(re.sub(r'[,.!?:;]', '', w.lower()), w)):
            cc.append(ch)
            owner.append(k)
    sm = SequenceMatcher(None, cc, wc, autojunk=False)
    t_of = {}
    for blk in sm.get_matching_blocks():
        for j in range(blk.size):
            t_of.setdefault(blk.a + j, wt[blk.b + j])
    starts = [None] * len(words)
    ci = 0
    for k, w in enumerate(words):
        n = len(norm(SPOKEN.get(re.sub(r'[,.!?:;]', '', w.lower()), w)))
        for j in range(ci, ci + n):
            if j in t_of:
                # сөздің ішіндегі позициясына түзету
                starts[k] = t_of[j] - (j - ci) * 0.06
                break
        ci += n
    # жоқ уақыттарды интерполяциялау
    idx = [k for k, s in enumerate(starts) if s is not None]
    for k in range(len(words)):
        if starts[k] is None:
            prev = max([i for i in idx if i < k], default=None)
            nxt = min([i for i in idx if i > k], default=None)
            if prev is None:
                starts[k] = starts[nxt] - 0.25 * (nxt - k)
            elif nxt is None:
                starts[k] = starts[prev] + 0.3 * (k - prev)
            else:
                starts[k] = starts[prev] + (starts[nxt] - starts[prev]) * (k - prev) / (nxt - prev)
    # монотонды + сөйлеу басталуынан ерте емес
    out = []
    last = -1
    for k, w in enumerate(words):
        s = max(starts[k], last + 0.08, 0)
        on = [o for o in onsets if o <= s + 0.02]
        # егер уақыт үнсіздікке түссе, келесі onset-ке жылжытамыз
        nxt_on = [o for o in onsets if o > s]
        s = s if _is_voiced(s) else (nxt_on[0] if nxt_on else s)
        last = s
        out.append(dict(w=w, s=s))
    for k in range(len(out)):
        out[k]['e'] = out[k + 1]['s'] if k + 1 < len(out) else total
    return out


_env = None


def _is_voiced(t):
    e, hop = _env
    i = int(t / hop)
    return 0 <= i < len(e) and e[max(0, i - 1):i + 2].max() > 0


def voiced_env(wav, thr_db=-40):
    a, sr = sf.read(wav, dtype='float32')
    hop = 0.01
    n = int(len(a) / (sr * hop))
    fr = a[:n * int(sr * hop)].reshape(n, -1)
    db = 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)
    v = (db > thr_db).astype(np.float32)
    on = [i * hop for i in range(1, n) if v[i] and not v[i - 1]]
    if v[0]:
        on = [0.0] + on
    return (v, hop), on


# ---------------------------------------------------------------- CTC forced alignment (MMS)
TRANSLIT = dict(zip('абвгғдеёжзийкқлмнңоөпрстуұүфхһцчшщъыіьэюя',
                    ['a','a','b','v','g','g','d','e','yo','zh','z','i','y','k','k','l','m','n','n','o','o','p','r','s','t',
                     'u','u','u','f','kh','h','ts','ch','sh','shch','','y','i','','e','yu','ya']))
SPOKEN = {'sanroom': 'sanrum', 'sanroom-ға': 'санрумға', 'мдф': 'эмдеэф', 'whatsapp-қа': 'уатсапқа',
          '80': 'сексен', '100-дік': 'жүздік',
          # туралау үшін айтылған түрі (субтитрде жазылуы өзгермейді)
          'эльза': 'әлізә', 'элина': 'әлина', 'белла': 'мұбайлы', 'барлығының': 'барлығы'}
_aligner = None


def romanize(word):
    w = re.sub(r'[,.!?:;]', '', word.lower())
    w = SPOKEN.get(w, w)
    return ''.join(TRANSLIT.get(ch, ch if ch.isascii() and ch.isalpha() else '') for ch in w)


def ctc_align(wav, text, total):
    """Әр сөздің нақты басталуы/аяқталуы: MMS CTC + Viterbi (20 мс қадам)."""
    global _aligner
    import torch
    from transformers import AutoTokenizer, Wav2Vec2ForCTC
    from scipy.signal import resample_poly
    name = 'MahmoudAshraf/mms-300m-1130-forced-aligner'
    if _aligner is None:
        _aligner = (AutoTokenizer.from_pretrained(name), Wav2Vec2ForCTC.from_pretrained(name).eval())
    tok, model = _aligner
    a, sr = sf.read(wav, dtype='float32')
    a = resample_poly(a, 16000, sr).astype(np.float32)
    a = (a - a.mean()) / (a.std() + 1e-7)
    with torch.inference_mode():
        lp = torch.log_softmax(model(torch.from_numpy(a)[None]).logits[0], -1).numpy()
    T = lp.shape[0]
    hop = len(a) / 16000 / T
    words = text.split()
    voc = tok.get_vocab()
    ids, owner = [], []
    for k, w in enumerate(words):
        for ch in romanize(w):
            ids.append(voc[ch])
            owner.append(k)
    L = len(ids)
    S = 2 * L + 1
    lab = [0 if i % 2 == 0 else ids[i // 2] for i in range(S)]
    NEG = -1e30
    dp = np.full((T, S), NEG)
    bp = np.zeros((T, S), np.int8)
    dp[0, 0] = lp[0, 0]
    dp[0, 1] = lp[0, lab[1]]
    em = lp[:, lab]
    for t in range(1, T):
        prev = dp[t - 1]
        c0 = prev
        c1 = np.concatenate([[NEG], prev[:-1]])
        c2 = np.concatenate([[NEG, NEG], prev[:-2]])
        skip_ok = np.array([s % 2 == 1 and s >= 2 and lab[s] != lab[s - 2] for s in range(S)])
        c2 = np.where(skip_ok, c2, NEG)
        st = np.stack([c0, c1, c2])
        bp[t] = st.argmax(0)
        dp[t] = st.max(0) + em[t]
    s = S - 1 if dp[-1, S - 1] > dp[-1, S - 2] else S - 2
    path = [0] * T
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(bp[t, s])
    first, last = {}, {}
    for t, s in enumerate(path):
        if s % 2 == 1:
            k = owner[s // 2]
            first.setdefault(k, t)
            last[k] = t
    out = []
    for k, w in enumerate(words):
        out.append(dict(w=w, s=round(first[k] * hop, 3), e=round((last[k] + 1) * hop, 3)))
    return out


# ---------------------------------------------------------------- prep
def prep():
    os.makedirs(B, exist_ok=True)
    plan = {}
    for key, c in CLIPS.items():
        wav = clean_source(c['src'], c.get('denoise_mix', 0.85))
        regs = speech_regions(wav, *c['rng'])
        if c.get('keep_tail'):
            regs[-1] = (regs[-1][0], snap(c['rng'][1], up=True))
        cw = f'{B}/{key}_voice.wav'
        d = cut_audio(wav, regs, cw)
        if c.get('tail_boost'):
            boost_tail(cw, *c['tail_boost'])
        global _env
        _env, onsets = voiced_env(cw)
        ww = whisper_words(cw)            # тек тексеру үшін (транскрипт)
        # CTC-ны Whisper естіген мәтінмен (айтылым бойынша) туралап, бекітілген сөздерге әріп деңгейінде көшіреміз
        wwr = [w for w in ww if romanize(w['w'])]
        tw = ctc_align(cw, ' '.join(w['w'] for w in wwr), d)
        wc = align(c['text'], tw, d, onsets)
        wa = align(c['text'], ww, d, onsets)
        # ерте шықпау үшін: CTC мен Whisper бағалауларының кешірегі
        words, last = [], -1
        for x, y in zip(wc, wa):
            st = max(x['s'], y['s'], last + 0.06)
            words.append(dict(w=x['w'], s=round(st, 3)))
            last = st
        snap_to_onsets(cw, words)
        for k in range(len(words)):
            words[k]['e'] = words[k + 1]['s'] if k + 1 < len(words) else max(wc[k]['e'], words[k]['s'] + 0.3)
        plan[key] = dict(regs=regs, dur=d, words=words, whisper=ww)
        print(f'{key}: {len(regs)} бөлік, {d:.2f} с')
        print('   ', ' '.join(f"{w['w']}@{w['s']:.2f}" for w in words))
    json.dump(plan, open(f'{B}/plan.json', 'w'), ensure_ascii=False, indent=1)


# ---------------------------------------------------------------- видео бөліктері
ENC = ['-c:v', 'libx264', '-preset', 'medium', '-crf', '14', '-pix_fmt', 'yuv420p', '-r', str(FPS), '-an']


def crop_filter(z, cx=0.45, cy=0.40):
    if z == 1.0:
        return f'scale={W}:{H}:flags=lanczos'
    return (f'crop=iw/{z}:ih/{z}:(iw-iw/{z})*{cx}:(ih-ih/{z})*{cy},'
            f'scale={W}:{H}:flags=lanczos')


def voice_to_src(regs, t):
    acc = 0.0
    for s, e in regs:
        if t <= acc + (e - s):
            return s + (t - acc)
        acc += e - s
    return regs[-1][1]


def render_speaker(key, regs, pre=0.0, post=0.0, tail=0.0, words=None):
    c = CLIPS[key]
    src = f'{SRC}/{c["src"]}.MOV'
    sdur = dur(src)
    # зум шекаралары: сөз болса, оның басталуына (дыбыс уақыты → бастапқы уақыт), кадрға тураланған
    zoom = []
    for t, zz in c['zoom']:
        if isinstance(t, str):
            w = next(x for x in words if norm(x['w']) == t)
            t = snap(voice_to_src(regs, max(0, w['s'] - 0.04)))
        zoom.append((t, zz))
    # шекара бір бөліктің ортасына түссе, сол жерден таза кесу
    cuts = [t for t, _ in zoom[1:]]
    nregs = []
    for s, e in regs:
        pts = [s] + [t for t in cuts if s + 0.05 < t < e - 0.05] + [e]
        nregs += list(zip(pts[:-1], pts[1:]))
    regs = nregs
    parts, fl = [], []
    for i, (s, e) in enumerate(regs):
        z = [zz for t, zz in zoom if t <= (s + e) / 2][-1]
        ee = e + (post if i == len(regs) - 1 else 0) + (tail if i == len(regs) - 1 else 0)
        ee = min(ee, snap(sdur))
        extra = (post + tail) - (ee - e) if i == len(regs) - 1 else 0
        f = f'[0:v]trim={s:.4f}:{ee:.4f},setpts=PTS-STARTPTS,fps={FPS},{crop_filter(z, cy=c.get("zoom_cy", 0.40))},setsar=1'
        if i == 0 and pre:
            f += f',tpad=start_duration={pre}:start_mode=clone'
        if extra > 1e-3:
            f += f',tpad=stop_duration={extra:.4f}:stop_mode=clone'
        fl.append(f + f'[v{i}]')
        parts.append(f'[v{i}]')
    fc = ';'.join(fl) + ';' + ''.join(parts) + f'concat=n={len(parts)}:v=1:a=0[v]'
    out = f'{B}/{key}_video.mp4'
    sh(['ffmpeg', '-v', 'error', '-y', '-i', src, '-filter_complex', fc, '-map', '[v]', *ENC, out])
    return out


def render_broll(key, words, length, offset):
    """offset: дене видеосы дыбыстан offset секунд ерте басталады (ауысу үшін)."""
    c = CLIPS[key]
    # бөлімдердің видео-уақыттағы басы
    marks, wi = [], 0
    for anchor, clips in c['broll']:
        while norm(words[wi]['w']) != norm(anchor):
            wi += 1
        marks.append((words[wi]['s'] + offset, clips))
    marks[0] = (0.0, marks[0][1])
    shots = []
    for k, (t0, clips) in enumerate(marks):
        t1 = marks[k + 1][0] if k + 1 < len(marks) else length
        n = len(clips)
        for j, name in enumerate(clips):
            a = snap(t0 + (t1 - t0) * j / n)
            b = snap(t0 + (t1 - t0) * (j + 1) / n) if not (k + 1 == len(marks) and j + 1 == n) else snap(length, up=True)
            shots.append((name, b - a))
    inputs, fl, parts = [], [], []
    for i, (name, d) in enumerate(shots):
        name, _, at = name.partition('@')
        src = f'{SRC}/{name}.MOV'
        sd = dur(src)
        ss = max(0.0, min(0.35, sd - d - 0.05)) if sd - d < 1.0 else (sd - d) / 2
        if at:
            ss = min(float(at), max(0.0, sd - d - 0.05))
        inputs += ['-ss', f'{ss:.3f}', '-t', f'{d + 0.2:.3f}', '-i', src]
        fl.append(f'[{i}:v]fps={FPS},trim=0:{d:.4f},setpts=PTS-STARTPTS,scale={W}:{H}:flags=lanczos,setsar=1,'
                  f'tpad=stop_duration=0.2:stop_mode=clone,trim=0:{d:.4f}[v{i}]')
        parts.append(f'[v{i}]')
    fc = ';'.join(fl) + ';' + ''.join(parts) + f'concat=n={len(parts)}:v=1:a=0[v]'
    out = f'{B}/{key}_video.mp4'
    sh(['ffmpeg', '-v', 'error', '-y', *inputs, '-filter_complex', fc, '-map', '[v]', *ENC, out])
    print('   B-roll:', ', '.join(f'{n}:{d:.2f}' for n, d in shots))
    return out


# ---------------------------------------------------------------- ауысулар (xfade custom, gbrp)
def _pix(src, x, y):
    return f'if(eq(PLANE,0),{src}0({x},{y}),if(eq(PLANE,1),{src}1({x},{y}),{src}2({x},{y})))'


def tr_zoom_flash(n=6):
    """Zoom-punch: кадр радиалды бұлыңғырлықпен ішке кіреді, ақ жарқыл, келесі кадр үлкейген күйден орнына түседі."""
    q = '(1-P)'
    k = f'sin(PI*{q})'

    def side(src, u):
        s = f'(1+0.9*pow({u},2))'
        acc = []
        for j in range(n):
            sj = f'({s}*(1+{j}*0.028*{k}))'
            x = f'clip(W/2+(X-W/2)/{sj},0,W-1)'
            y = f'clip(H/2+(Y-H/2)/{sj},0,H-1)'
            acc.append(_pix(src, x, y))
        return '((' + ')+('.join(acc) + f'))/{n}'
    v = f'if(lt({q},0.5),{side("a", f"(2*{q})")},{side("b", f"(2-2*{q})")})'
    w = f'(0.9*pow({k},5))'
    return f'({v})*(1-{w})+255*{w}'


def tr_whip_pan(n=16):
    """Whip-pan: жылдам көлденең сырғу, бағыт бойынша motion blur, аздаған жарық."""
    q = '(1-P)'
    e = f'if(lt({q},0.5),4*pow({q},3),1-pow(-2*{q}+2,3)/2)'
    off = f'(({e})*W)'
    spread = f"(60*sin(PI*{q}))"
    acc = []
    for j in range(n):
        dx = f'({(j - (n - 1) / 2) / ((n - 1) / 2):.4f}*{spread})'
        x = f'clip(X+{off}+{dx},0,2*W-1)'
        acc.append(f'if(lt({x},W),{_pix("a", x, "Y")},{_pix("b", f"{x}-W", "Y")})')
    v = '((' + ')+('.join(acc) + f'))/{n}'
    w = f'(0.22*pow(sin(PI*{q}),2))'
    return f'({v})*(1-{w})+255*{w}'


def make_gradient(y0=1040, strength=0.82):
    """Астыңғы бөлікке қара градиент (мөлдірден қараға), субтитр оқылуы үшін."""
    a = np.zeros((H, W), np.float32)
    yy = np.arange(H)
    t = np.clip((yy - y0) / (H - y0), 0, 1)
    a[:] = (strength * (t * t * (3 - 2 * t)) ** 0.9)[:, None]
    img = np.zeros((H, W, 4), np.uint8)
    img[..., 3] = (a * 255).astype(np.uint8)
    Image.fromarray(img, 'RGBA').save(f'{B}/gradient.png')


# ---------------------------------------------------------------- графика
def font(size, w='ExtraBold'):
    return ImageFont.truetype(f'{FONTS}/Montserrat-{w}.ttf', size)


def make_logo():
    lg = Image.open(f'{ROOT}/logo_sanroom.png')
    tw = 330
    lg = lg.resize((tw, round(lg.height * tw / lg.width)), Image.LANCZOS)
    # жұқа ақ жарық (фон емес): қара әріптер қою қабырғада оқылсын
    a = lg.split()[3]
    glow = Image.new('RGBA', lg.size, (255, 255, 255, 0))
    glow.putalpha(a.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(6)).point(lambda v: int(v * 0.55)))
    pad = 20
    canvas = Image.new('RGBA', (lg.width + 2 * pad, lg.height + 2 * pad), (0, 0, 0, 0))
    g2 = Image.new('RGBA', canvas.size, (255, 255, 255, 0))
    g2.paste(glow, (pad, pad))
    canvas = Image.alpha_composite(canvas, g2)
    canvas.alpha_composite(lg, (pad, pad))
    canvas.save(f'{B}/logo_1080.png')
    return canvas.size, pad


def make_hook_png(lines, y_top):
    img = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    maxw = SAFE['x1'] - SAFE['x0'] - 40
    size = 96
    while True:
        f = font(size, 'Black')
        if all(d.textlength(t, font=f) + 30 <= maxw for t, _ in lines):
            break
        size -= 2
    col = {'w': (255, 255, 255), 'y': (255, 221, 0), 'red': (255, 255, 255)}
    y = y_top
    lh = int(size * 1.12)
    for t, c in lines:
        tw = d.textlength(t, font=f)
        x = (W - tw) / 2
        if c == 'red':
            bx = [x - 22, y - 4, x + tw + 22, y + lh + 4]
            d.rounded_rectangle(bx, radius=18, fill=(230, 0, 18))
            d.text((x, y + 6), t, font=f, fill=col[c])
            y += lh + 14
        else:
            d.text((x, y), t, font=f, fill=col[c], stroke_width=8, stroke_fill=(0, 0, 0))
            y += lh
    # көлеңке
    sh_ = img.split()[3].filter(ImageFilter.GaussianBlur(10)).point(lambda v: int(v * 0.5))
    shadow = Image.new('RGBA', img.size, (0, 0, 0, 0))
    shadow.putalpha(sh_)
    out = Image.new('RGBA', img.size, (0, 0, 0, 0))
    out.alpha_composite(shadow, (0, 6))
    out.alpha_composite(img)
    bb = out.getbbox()
    assert bb[0] >= SAFE['x0'] and bb[2] <= SAFE['x1'] and bb[1] >= SAFE['y0'] and bb[3] <= SAFE['y1'], bb
    out.save(f'{B}/hook.png')
    print(f'   хук: шрифт {size}px, bbox {bb}')
    return bb


# ---------------------------------------------------------------- Hormozi субтитр (ASS)
SUB_SIZE = 60
SUB_Y = 1372         # \an2 төменгі шегі (safe y1=1393)


def ass_time(t):
    t = max(0, t)
    return f'{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}'


SUB_FONT = 'JostKZ-ExtraBold.ttf'      # Futura PT ExtraBold-қа ұқсас (Jost + қазақ әріптері)


def clean_word(w):
    """Экранда сөз соңындағы тыныс белгілері көрсетілмейді."""
    return re.sub(r'[,.!?:;]+$', '', w)


def chunk_words(words):
    """Бір қатарға 2–3 сөз (safe zone еніне сыяды). Әр сөйлем DP арқылы бөлінеді:
    жалғыз сөзге айыппұл, үтірден кейінгі үзіліске бонус."""
    f = ImageFont.truetype(f'{FONTS}/{SUB_FONT}', SUB_SIZE)
    maxw = SAFE['x1'] - SAFE['x0'] - 40
    d = ImageDraw.Draw(Image.new('RGB', (10, 10)))

    def fits(ws):
        return d.textlength(' '.join(clean_word(x['w']).upper() for x in ws), font=f) <= maxw

    def cost(ws):
        c = {1: 8.0, 2: 1.0, 3: 1.3}[len(ws)]
        c += sum(0.8 for x in ws[:-1] if x['w'].endswith(','))     # қатар ортасында үтір
        c -= 0.4 if ws[-1]['w'].endswith(',') else 0
        return c
    sents, cur = [], []
    for w in words:
        cur.append(w)
        if re.search(r'[.!?]$', w['w']):
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    out = []
    for sw in sents:
        n = len(sw)
        best = [0.0] + [1e9] * n
        prev = [0] * (n + 1)
        for i in range(1, n + 1):
            for k in (1, 2, 3):
                if i - k >= 0 and (k == 1 or fits(sw[i - k:i])):
                    c = best[i - k] + cost(sw[i - k:i])
                    if c < best[i]:
                        best[i], prev[i] = c, i - k
        seg, i = [], n
        while i > 0:
            seg.append(sw[prev[i]:i])
            i = prev[i]
        out += seg[::-1]
    return out


HOOK_FONT_MAX = 80


def hook_events(phrases, words, end_t):
    """Хук: бір жолақта фразалар кезек-кезек ауысады (pop-in), адамды жаппайды."""
    f = font(HOOK_FONT_MAX, 'Black')
    d = ImageDraw.Draw(Image.new('RGB', (10, 10)))
    maxw = SAFE['x1'] - SAFE['x0'] - 50
    sizes = []
    for t, _, _ in phrases:
        size = HOOK_FONT_MAX
        while d.textlength(t, font=font(size, 'Black')) > maxw:
            size -= 2
        sizes.append(size)
    # libass өлшемі = ascent+descent биіктігі; PIL өлшемі = em. Сондықтан түрлендіреміз
    from fontTools.ttLib import TTFont
    hh = TTFont(f'{FONTS}/Montserrat-Black.ttf')
    ratio = (hh['hhea'].ascent - hh['hhea'].descent) / hh['head'].unitsPerEm
    fss = [round(z * ratio) for z in sizes]
    times = []
    for t, c, anchor in phrases:
        if anchor is None:
            times.append(0.0)
        else:
            w = next(x for x in words if norm(x['w']) == anchor)
            times.append(w['s'] + SUB_DELAY)
    y = sum(HOOK_STRIP) // 2
    ev = []
    for i, (t, c, _) in enumerate(phrases):
        t0, t1 = times[i], times[i + 1] if i + 1 < len(phrases) else end_t
        style = 'HookRed' if c == 'red' else 'Hook'
        col = r'\c&H00DDFF&' if c == 'y' else ''
        fade_out = 150 if i + 1 == len(phrases) else 0
        tag = (r'{\an5\pos(' + f'{W // 2},{y}' + r')\fs' + str(fss[i]) + col +
               r'\fad(60,' + str(fade_out) + r')\fscx135\fscy135\t(0,140,\fscx100\fscy100)}')
        ev.append(f'Dialogue: 1,{ass_time(t0)},{ass_time(t1)},{style},,0,0,0,,{tag}{t}')
    print(f'   хук: em {sizes} (ASS fs {fss}), ' + ', '.join(f'{p[0]}@{t:.2f}' for p, t in zip(phrases, times)))
    return ev


def make_ass(all_words, end_t, extra=()):
    """all_words: финал уақыт сызығындағы сөздер (s, e). Сөз s+0.1-де шығады; анимация жоқ."""
    hdr = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Hook,Montserrat Black,{HOOK_FONT_MAX},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,6,3,5,0,0,0,1
Style: HookRed,Montserrat Black,{HOOK_FONT_MAX},&H00FFFFFF,&H00FFFFFF,&H001200E6,&H00000000,0,0,0,0,100,100,0,0,3,10,0,5,0,0,0,1
Style: Sub,Jost KZ,{SUB_SIZE},&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,0,0,0,0,100,100,0,0,1,5,3,2,{SAFE['x0']},{W - SAFE['x1']},0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    chunks = chunk_words(all_words)
    for ci, ch in enumerate(chunks):
        c_end = chunks[ci + 1][0]['s'] + SUB_DELAY if ci + 1 < len(chunks) else end_t
        c_end = min(c_end, ch[-1]['e'] + SUB_DELAY + 0.6) if ci + 1 < len(chunks) else c_end
        for k, w in enumerate(ch):
            t0 = w['s'] + SUB_DELAY
            t1 = ch[k + 1]['s'] + SUB_DELAY if k + 1 < len(ch) else c_end
            if t1 - t0 < 0.02:
                continue
            toks = []
            for j, x in enumerate(ch):
                t = clean_word(x['w']).upper().replace('{', '').replace('}', '')
                # анимациясыз: айтылған сөз ақ, әлі айтылмағаны көрінбейді (орны сақталады, қатар жылжымайды)
                toks.append((r'{\alpha&H00&}' if j <= k else r'{\alpha&HFF&}') + t)
            ev.append(f'Dialogue: 0,{ass_time(t0)},{ass_time(t1)},Sub,,0,0,0,,'
                      + r'{\an2\pos(' + f'{W // 2},{SUB_Y}' + ')}' + ' '.join(toks))
    return hdr + '\n'.join(list(extra) + ev) + '\n'


# ---------------------------------------------------------------- render
def render(combo):
    h, b, c = combo.split('_')
    plan = json.load(open(f'{B}/plan.json'))
    P = {k: plan[k] for k in (h, b, c)}
    half = TR / 2
    LA, LB, LC = P[h]['dur'], P[b]['dur'], P[c]['dur']
    tail = CLIPS[c].get('tail', 0.6)
    print(f'{combo}: hook {LA:.2f} + body {LB:.2f} + cta {LC:.2f} + tail {tail}')

    vh = render_speaker(h, P[h]['regs'], post=half, words=P[h]['words'])
    vb = render_broll(b, P[b]['words'], LB + TR, offset=half)
    vc = render_speaker(c, P[c]['regs'], pre=half, tail=tail, words=P[c]['words'])
    dh, db_, dc = dur(vh), dur(vb), dur(vc)
    total = LA + LB + LC + tail
    print(f'   видео бөліктері: {dh:.3f} {db_:.3f} {dc:.3f}; жалпы {total:.3f}')

    # дауыс: үш бөлік қатар + соңына үнсіздік
    voice = f'{B}/{combo}_voice.wav'
    parts = [sf.read(f'{B}/{k}_voice.wav', dtype='float32')[0] for k in (h, b, c)]
    sr = 48000
    y = np.concatenate(parts + [np.zeros(int(tail * sr) + sr, np.float32)])
    sf.write(voice, y, sr)

    # субтитр сөздері финал уақытында
    allw = []
    for k, off in ((h, 0), (b, LA), (c, LA + LB)):
        for w in P[k]['words']:
            allw.append(dict(w=w['w'], s=w['s'] + off, e=w['e'] + off))
    ass = f'{B}/{combo}.ass'
    open(ass, 'w').write(make_ass(allw, LA + LB + LC + 0.5, hook_events(CLIPS[h]['hook'], P[h]['words'], LA + CLIPS[h].get('hook_hold', 0.0))))

    # дыбыс эффектілері
    import sfx
    fx = np.zeros((int((total + 1) * sr), 2), np.float32)
    sfx.place(fx, sfx.pop(), 0.02, 0.8)
    for tc in (LA, LA + LB):                               # ауысу ортасы = дауыс шекарасы
        sfx.place(fx, sfx.whoosh(0.6), tc - 0.3, 1.0)
    for i, w in enumerate(allw):
        nw = norm(w['w'])
        for trig, kind in SFX_RULES:
            if not nw.startswith(norm(trig)):
                continue
            if kind == 'ding':                                 # сөз айтылып біткен соң
                t = min(w['e'], w['s'] + 0.62) - 0.02
                sfx.place(fx, sfx.ding(), t, 1.0)
            elif kind == 'drop':
                t = w['s'] + SUB_DELAY
                sfx.place(fx, sfx.drop(), t, 0.9)
            elif kind == 'notify':
                t = w['s'] + SUB_DELAY
                sfx.place(fx, sfx.notify(), t, 0.9)
            print(f'   SFX {kind} {t:.2f}')
    fxw = f'{B}/{combo}_sfx.wav'
    sf.write(fxw, fx, sr)
    make_gradient()

    (lw, lh), pad = make_logo()
    logo_y = SAFE['y0'] - pad          # логотиптің өзі y=232-ден басталады (pad = глоу шеті)

    off1 = LA + half - TR
    off2 = LA + LB + half - TR
    os.makedirs(OUT, exist_ok=True)
    out = f'{OUT}/{combo}.mp4'
    fc = (
        f"[0:v]format=gbrp[a0];[1:v]format=gbrp[a1];[2:v]format=gbrp[a2];"
        f"[a0][a1]xfade=transition=custom:duration={TR}:offset={off1:.4f}:expr='{tr_zoom_flash()}'[x1];"
        f"[x1][a2]xfade=transition=custom:duration={TR}:offset={off2:.4f}:expr='{tr_whip_pan()}'[x2];"
        # 4K-детализация ~22% + түсті жақсарту ~22%
        f"[x2]format=yuv420p,cas=strength=0.22,unsharp=5:5:0.22:3:3:0,"
        f"eq=contrast=1.06:saturation=1.16:brightness=0.012:gamma=1.02[g];"
        f"[7:v]format=rgba[gr];[g][gr]overlay=0:0[gg];"
        f"[3:v]format=rgba[lg];[gg][lg]overlay=x=(W-w)/2:y={logo_y}[l];"
        f"[l]subtitles={ass}:fontsdir={FONTS}[v];"
        # дыбыс: дауыс 270% + лимитер, + SFX (музыка жоқ)
        f"[5:a]aformat=sample_rates=48000:channel_layouts=mono,acompressor=threshold=-20dB:ratio=2.5:attack=5:release=80,"
        f"volume={VOICE_GAIN},alimiter=limit=0.94:level=disabled,pan=stereo|c0=c0|c1=c0[vo];"
        f"[6:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={SFX_GAIN}[mu];"
        f"[vo][mu]amix=inputs=2:duration=first:normalize=0,atrim=0:{total:.4f},alimiter=limit=0.97:level=disabled[a]"
    )
    sh(['ffmpeg', '-v', 'error', '-y', '-i', vh, '-i', vb, '-i', vc,
        '-loop', '1', '-i', f'{B}/logo_1080.png', '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=mono',
        '-i', voice, '-i', fxw, '-loop', '1', '-i', f'{B}/gradient.png',
        '-filter_complex', fc, '-map', '[v]', '-map', '[a]', '-t', f'{total:.4f}',
        '-c:v', 'libx264', '-preset', 'slow', '-crf', '17', '-profile:v', 'high', '-pix_fmt', 'yuv420p',
        '-r', str(FPS), '-c:a', 'aac', '-b:a', '192k', '-ar', '48000', '-movflags', '+faststart', out])
    print('   ->', out, f'{dur(out):.2f} с')


if __name__ == '__main__':
    if sys.argv[1] == 'prep':
        prep()
    else:
        for combo in sys.argv[2:] if sys.argv[1] == 'render' else sys.argv[1:]:
            render(combo)

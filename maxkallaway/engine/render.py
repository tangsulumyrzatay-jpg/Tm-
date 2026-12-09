# Reels рендері: cam/VO кесінділер, хук (адам маскасының артында), сөзден-сөзге субтитр, ақ/қызыл UI сахналары.
# Тек таза кесу; кадр зумы тұрақты (1,0 / 1,2); экрандағы сөз = сөз уақыты + TEXT_DELAY.
import sys, os, math, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import timeline as tl, vio, audio
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
SAFE = (96, 232, 984, 1393)
RED = (208, 40, 36); GOLD = (255, 193, 37); BLACK = (17, 17, 17); WHITE = (255, 255, 255); GREY = (120, 120, 120)

class Fonts:
    def __init__(self, d): self.d = d; self.c = {}
    def get(self, fam, size, var):
        k = (fam, size, var)
        if k not in self.c:
            f = ImageFont.truetype(os.path.join(self.d, fam + '.ttf'), size)
            f.set_variation_by_name(var); self.c[k] = f
        return self.c[k]

def sprite(text, font, fill, stroke=0, sfill=BLACK):
    """RGBA сурет + (ox, oy): сол-негізгі сызық нүктесінен суреттің жоғарғы-сол бұрышына дейінгі ығысу."""
    l, t, r, b = font.getbbox(text, anchor='ls', stroke_width=stroke)
    pad = 4
    im = Image.new('RGBA', (r - l + 2*pad, b - t + 2*pad), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((pad - l, pad - t), text, font=font, fill=fill, anchor='ls', stroke_width=stroke, stroke_fill=sfill)
    return im, (l - pad, t - pad), font.getlength(text)

def fit(F, fam, var, text, maxw, size):
    while size > 20 and F.get(fam, size, var).getlength(text) > maxw: size -= 2
    return F.get(fam, size, var)

def ease(x): x = min(max(x, 0), 1); return 1 - (1 - x) ** 3

class El:
    """Сахна элементі: t-тан бастап көрінеді, жұмсақ pop (масштаб 0,86→1, 0,15 с)."""
    def __init__(self, im, x, y, t, t_end=1e9, pop=True):
        self.im, self.x, self.y, self.t, self.t_end, self.pop = im, x, y, t, t_end, pop
    def draw(self, base, T):
        if T < self.t or T >= self.t_end: return
        im = self.im; x, y = self.x, self.y
        if self.pop:
            k = ease((T - self.t) / 0.15)
            if k < 1:
                s = 0.86 + 0.14 * k
                w, h = max(1, int(im.width * s)), max(1, int(im.height * s))
                cx, cy = x + im.width / 2, y + im.height / 2
                im = im.resize((w, h), Image.BILINEAR); x, y = cx - w / 2, cy - h / 2
                a = np.asarray(im).copy(); a[..., 3] = (a[..., 3] * min(1, k * 1.6)).astype(np.uint8); im = Image.fromarray(a)
        base.alpha_composite(im, (int(round(x)), int(round(y))))

def text_el(F, fam, var, size, text, fill, t, cx=None, base_y=0, x=None, maxw=880, stroke=0, sfill=BLACK, t_end=1e9):
    f = fit(F, fam, var, text, maxw, size)
    im, (ox, oy), adv = sprite(text, f, fill, stroke, sfill)
    if x is None: x = cx - adv / 2
    return El(im, x + ox, base_y + oy, t, t_end)

def row_els(F, parts, base_y, cx=540, gap=None, maxw=880):
    """parts: [(text, fam, var, size, fill, t)] бір жолға ортаға; әр бөлік өз уақытында; енге сыйғызылады."""
    while True:
        f0 = F.get(parts[0][1], parts[0][3], parts[0][2])
        tot = sum(F.get(p[1], p[3], p[2]).getlength(p[0]) for p in parts) + f0.getlength(' ') * (len(parts) - 1)
        if tot <= maxw or parts[0][3] < 30: break
        parts = [(a, b, c, d - 4, e, f) for a, b, c, d, e, f in parts]
    sp = []
    for text, fam, var, size, fill, t in parts:
        f = F.get(fam, size, var); im, off, adv = sprite(text, f, fill); sp.append((im, off, adv, t, f))
    g = gap if gap is not None else sp[0][4].getlength(' ')
    total = sum(s[2] for s in sp) + g * (len(sp) - 1)
    x = cx - total / 2; els = []
    for im, (ox, oy), adv, t, f in sp:
        els.append(El(im, x + ox, base_y + oy, t)); x += adv + g
    return els

def rrect(size, r, fill, outline=None, width=0):
    im = Image.new('RGBA', size, (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), r, fill=fill, outline=outline, width=width)
    return im

def logo_rgba(path):
    a = np.asarray(Image.open(path).convert('RGB')).astype(np.float32)
    alpha = np.clip((255 - a.min(2)) * 1.6, 0, 255)
    rgb = np.where(alpha[..., None] > 0, (a - (255 - alpha[..., None])) / np.maximum(alpha[..., None] / 255, 1e-3), 0)
    out = np.dstack([np.clip(rgb, 0, 255), alpha]).astype(np.uint8)
    im = Image.fromarray(out, 'RGBA'); return im.crop(im.getbbox())

# ───────────────────────── сахналар ─────────────────────────
def scene_rules(F, s, sh):
    els = [text_el(F, 'Inter', 'Black', 150, 'ҚАТЫСУ', BLACK, sh('Қатысу'), 540, 560),
           text_el(F, 'Inter', 'Black', 150, 'ШАРТТАРЫ', RED, sh('шарттары'), 540, 740)]
    els += row_els(F, [('өте', 'PlayfairItalic', 'Bold Italic', 150, BLACK, sh('өте')),
                       ('оңай', 'PlayfairItalic', 'Bold Italic', 150, BLACK, sh('оңай'))], 940)
    return (255, 255, 255), els, [(s, 'pop')]

def scene_receipt(F, s, sh, A):
    els = []
    rc = Image.new('RGBA', (740, 820), (0, 0, 0, 0)); d = ImageDraw.Draw(rc)
    pts = [(0, 0), (740, 0), (740, 780)] + [(740 - i * 37 - (18 if j else 0), 780 + (40 if j else 0)) for i in range(20) for j in (0, 1)][::1] + [(0, 780)]
    zig = [(0, 0), (740, 0), (740, 780)]
    for i in range(20): zig += [(740 - i * 37 - 18.5, 815), (740 - (i + 1) * 37, 780)]
    d.polygon(zig, fill=WHITE, outline=(226, 226, 226))
    for y in (190, 560):
        for x in range(40, 700, 28): d.line((x, y, x + 14, y), fill=(200, 200, 200), width=3)
    lg = A['logo'].copy(); lg.thumbnail((440, 140), Image.LANCZOS); rc.alpha_composite(lg, ((740 - lg.width) // 2, 50))
    els.append(El(rc, 170, 300, s))
    f = F.get('Inter', 160, 'Black'); w1 = f.getlength('50 000 '); w2 = f.getlength('₸'); x0 = 540 - (w1 + w2) / 2
    els.append(text_el(F, 'Inter', 'Black', 160, '50 000', RED, sh('50 000'), x=x0, base_y=700))
    els.append(text_el(F, 'Inter', 'Black', 160, '₸', RED, sh('теңгеден'), x=x0 + w1, base_y=700))
    els.append(text_el(F, 'PlayfairItalic', 'Bold Italic', 130, 'жоғары', BLACK, sh('жоғары'), 540, 830))
    els += row_els(F, [('сауда', 'Inter', 'Bold', 78, BLACK, sh('сауда')), ('жасау', 'Inter', 'Bold', 78, BLACK, sh('жасау'))], 1000)
    return (241, 241, 241), els, [(s, 'pop')]

def ig_glyph(sz, col):
    im = Image.new('RGBA', (sz, sz), (0, 0, 0, 0)); d = ImageDraw.Draw(im); w = max(3, sz // 11)
    d.rounded_rectangle((w, w, sz - w, sz - w), sz // 4, outline=col, width=w)
    c = sz // 2; r = sz // 5; d.ellipse((c - r, c - r, c + r, c + r), outline=col, width=w)
    d.ellipse((sz - w * 3.4, w * 2.2, sz - w * 2.2, w * 3.4), fill=col); return im

def scene_profile(F, s, sh, A):
    els = []
    hdr = Image.new('RGBA', (W, 620), (0, 0, 0, 0)); d = ImageDraw.Draw(hdr)
    d.text((540, 60), 'sanroom.kz_2', font=F.get('Inter', 62, 'Bold'), fill=BLACK, anchor='mm')
    cx, cy, R = 250, 270, 145
    d.ellipse((cx - R, cy - R, cx + R, cy + R), outline=RED, width=10)
    d.ellipse((cx - R + 18, cy - R + 18, cx + R - 18, cy + R - 18), fill=WHITE, outline=(230, 230, 230), width=2)
    lg = A['logo_s'].copy(); lg.thumbnail((175, 175), Image.LANCZOS); hdr.alpha_composite(lg, (cx - lg.width // 2, cy - lg.height // 2))
    for x, n, l in ((530, '349', 'жазба'), (722, '2 558', 'жазылушы'), (900, '3', 'жазылым')):
        d.text((x, cy - 28), n, font=F.get('Inter', 60, 'Bold'), fill=BLACK, anchor='mm')
        d.text((x, cy + 34), l, font=F.get('Inter', 32, 'Regular'), fill=GREY, anchor='mm')
    d.text((105, 475), 'Сантехника Мебель Ванна', font=F.get('Inter', 46, 'SemiBold'), fill=BLACK, anchor='lm')
    d.text((105, 535), 'Шымкент · Айтеке би 19/3', font=F.get('Inter', 38, 'Regular'), fill=GREY, anchor='lm')
    els.append(El(hdr, 0, 232, s, pop=False))
    ch = rrect((420, 116), 32, WHITE, RED, 5); g = ig_glyph(64, RED); ch.alpha_composite(g, (34, 26))
    ImageDraw.Draw(ch).text((242, 58), 'Instagram', font=F.get('Inter', 48, 'Bold'), fill=RED, anchor='mm')
    els.append(El(ch, 105, 850, sh('Instagram')))
    ch = rrect((420, 116), 32, BLACK); ImageDraw.Draw(ch).text((210, 58), 'TikTok', font=F.get('Inter', 48, 'Bold'), fill=WHITE, anchor='mm')
    els.append(El(ch, 555, 850, sh('TikTok')))
    t_b = sh('тіркелу'); t_c = t_b + 0.45
    b1 = rrect((870, 120), 28, RED); ImageDraw.Draw(b1).text((435, 60), 'Тіркелу', font=F.get('Inter', 58, 'Bold'), fill=WHITE, anchor='mm')
    b2 = rrect((870, 120), 28, (236, 236, 236)); ImageDraw.Draw(b2).text((435, 60), '✓ Тіркелдіңіз', font=F.get('Inter', 54, 'Bold'), fill=BLACK, anchor='mm')
    els.append(El(b1, 105, 1000, t_b, t_end=t_c)); els.append(El(b2, 105, 1000, t_c, pop=False))
    return (255, 255, 255), els, [(s, 'pop'), (t_c, 'click')]

class Check(El):
    def __init__(self, t0, t1):
        super().__init__(None, 0, 0, t0); self.t1 = t1
    def draw(self, base, T):
        if T < self.t: return
        k = ease((T - self.t) / 0.15); R = int(150 * (0.86 + 0.14 * k)); cx, cy = 540, 520
        d = ImageDraw.Draw(base); d.ellipse((cx - R, cy - R, cx + R, cy + R), fill=RED)
        if T >= self.t1:
            p = min(1, (T - self.t1) / 0.3)
            pts = [(cx - 70, cy + 5), (cx - 18, cy + 58), (cx + 78, cy - 52)]
            seg1 = min(1, p * 2.2); a, b, c = pts
            q = (a[0] + (b[0] - a[0]) * seg1, a[1] + (b[1] - a[1]) * seg1); d.line([a, q], fill=WHITE, width=30)
            if p > 0.45:
                s2 = (p - 0.45) / 0.55; r = (b[0] + (c[0] - b[0]) * s2, b[1] + (c[1] - b[1]) * s2)
                d.line([b, r], fill=WHITE, width=30); d.ellipse((b[0] - 15, b[1] - 15, b[0] + 15, b[1] + 15), fill=WHITE)

def scene_check(F, s, sh):
    els = [Check(sh('Осымен'), sh('болды'))]
    els += row_els(F, [('ҰТЫС', 'Inter', 'Black', 104, BLACK, sh('ұтыс', 'IMG_3062')), ('ОЙЫНЫНА', 'Inter', 'Black', 104, BLACK, sh('ойынына'))], 830)
    els += row_els(F, [('автоматты', 'PlayfairItalic', 'Bold Italic', 120, RED, sh('автоматты')), ('түрде', 'PlayfairItalic', 'Bold Italic', 120, RED, sh('түрде'))], 975)
    els.append(text_el(F, 'Inter', 'Black', 112, 'ҚАТЫСАСЫЗ', BLACK, sh('қатысасыз'), 540, 1120))
    return (255, 255, 255), els, [(sh('Осымен'), 'pop'), (sh('болды'), 'ding')]

def gift(sz=360):
    im = Image.new('RGBA', (sz, sz), (0, 0, 0, 0)); d = ImageDraw.Draw(im); u = sz / 360
    d.rectangle((40*u, 150*u, 320*u, 350*u), fill=RED); d.rectangle((25*u, 100*u, 335*u, 160*u), fill=(176, 26, 24))
    d.rectangle((160*u, 100*u, 200*u, 350*u), fill=GOLD); d.rectangle((25*u, 115*u, 335*u, 145*u), fill=GOLD)
    d.ellipse((85*u, 30*u, 180*u, 105*u), outline=GOLD, width=int(18*u)); d.ellipse((180*u, 30*u, 275*u, 105*u), outline=GOLD, width=int(18*u))
    return im

def scene_prizes(F, s, sh):
    g = gift(380)
    els = [El(g, 540 - 190, 380, s), text_el(F, 'Inter', 'Black', 140, 'ЖҮЛДЕЛЕРІМІЗ', RED, sh('жүлделеріміз'), 540, 960)]
    return (255, 255, 255), els, [(s, 'pop')]

def scene_ticket(F, s, sh):
    tk = Image.new('RGBA', (860, 480), (0, 0, 0, 0)); d = ImageDraw.Draw(tk)
    d.rounded_rectangle((0, 0, 859, 479), 34, fill=RED)
    for x in (0, 859): d.ellipse((x - 42, 240 - 42, x + 42, 240 + 42), fill=(0, 0, 0, 0))
    for y in range(30, 460, 30): d.line((655, y, 655, y + 14), fill=WHITE, width=4)
    f = fit(F, 'Inter', 'Black', 'ҰТЫС ОЙЫНЫ', 560, 92); d.text((330, 200), 'ҰТЫС ОЙЫНЫ', font=f, fill=WHITE, anchor='mm')
    d.text((330, 300), '6 – 25 ЖЕЛТОҚСАН', font=F.get('Inter', 44, 'Bold'), fill=WHITE, anchor='mm')
    g = gift(150); a = np.asarray(g).copy(); m = a[..., 3] > 0; a[m, :3] = 255; tk.alpha_composite(Image.fromarray(a), (682, 165))
    els = [El(tk, 110, 360, s), text_el(F, 'PlayfairItalic', 'Bold Italic', 150, 'бағыңызды', BLACK, sh('бағыңызды'), 540, 1060)]
    return (255, 255, 255), els, [(s, 'pop')]

# ───────────────────────── субтитр ─────────────────────────
def subtitle_groups(T, E, F):
    groups, cur = [], []
    for i, w in enumerate(T.words):
        cur.append(w)
        nxt = T.words[i + 1] if i + 1 < len(T.words) else None
        if w['text'] in E.BREAKS or f"{w['text']}@{w['clip']}" in E.BREAKS or nxt is None or nxt['T'] - w['T'] > 1.2: groups.append(cur); cur = []
    out = []
    for gi, g in enumerate(groups):
        items = []
        for w in g:
            f = F.get('Inter', 92 if w['key'] else 74, 'ExtraBold')
            im, off, adv = sprite(w['text'], f, GOLD if w['key'] else WHITE, 7, BLACK)
            items.append(dict(w=w, im=im, off=off, adv=adv, sp=f.getlength(' ')))
        lines, line, lw = [], [], 0
        for it in items:
            add = it['adv'] + (it['sp'] if line else 0)
            if line and lw + add > SAFE[2] - SAFE[0] - 20: lines.append(line); line, lw = [], 0; add = it['adv']
            line.append(it); lw += add
        lines.append(line)
        base = [1318] if len(lines) == 1 else [1215, 1318] if len(lines) == 2 else [1112, 1215, 1318]
        for li, ln in enumerate(lines):
            tw = sum(i['adv'] for i in ln) + sum(i['sp'] for i in ln[1:]); x = 540 - tw / 2
            for k, it in enumerate(ln):
                if k: x += it['sp']
                it['x'] = x + it['off'][0]; it['y'] = base[li] + it['off'][1]; x += it['adv']
                assert SAFE[0] - 8 <= it['x'] and it['x'] + it['im'].width <= SAFE[2] + 8, it['w']['text']
        start = g[0]['show']; end = g[-1]['show'] + 1.0
        if gi + 1 < len(groups): end = min(end, groups[gi + 1][0]['show'])
        out.append(dict(items=items, t0=start, t1=min(end, T.dur)))
    return out

def draw_subs(base, subs, Tm):
    for g in subs:
        if not (g['t0'] <= Tm < g['t1']): continue
        for it in g['items']:
            t = it['w']['show']
            if Tm < t: continue
            El(it['im'], it['x'], it['y'], t).draw(base, Tm)

# ───────────────────────── негізгі ─────────────────────────
def main(edit, S, out_mp4, test_frames=None):
    E = tl.load(edit); T = tl.TL(E); F = Fonts(f'{S}/fonts')
    A = dict(logo=logo_rgba(f'{S}/logo_full.png')); A['logo_s'] = A['logo'].crop((0, 0, int(A['logo'].height * 0.62), A['logo'].height))
    widx = {}
    for (c, s, w, k), tw in zip(E.WORDS, T.words): widx.setdefault(w, []).append((c, tw['show']))
    def sh(word, clip=None):
        return [t for cc, t in widx[word] if clip is None or cc == clip][0]
    # VO сахналары
    vo_T0 = min(p['T0'] for p in T.pieces if p['kind'] == 'vo'); vo_T1 = max(p['T1'] for p in T.pieces if p['kind'] == 'vo')
    scenes = []
    for i, (anchor, kind, src, a) in enumerate(E.SCENES):
        t0 = vo_T0 if i == 0 else T.out(*anchor)
        t1 = T.out(*E.SCENES[i + 1][0]) if i + 1 < len(E.SCENES) else vo_T1
        scenes.append(dict(kind=kind, src=src, a=a, T0=t0, T1=t1))
    sfx_ev = []
    for sc in scenes:
        if sc['kind'] != 'anim': continue
        s = sc['T0']; n = sc['src']
        if n == 'rules': r = scene_rules(F, s, sh)
        elif n == 'receipt': r = scene_receipt(F, s, sh, A)
        elif n == 'profile': r = scene_profile(F, s, sh, A)
        elif n == 'check': r = scene_check(F, s, sh)
        elif n == 'prizes': r = scene_prizes(F, s, sh)
        elif n == 'ticket': r = scene_ticket(F, s, sh)
        sc['bg'], sc['els'], ev = r; sfx_ev += ev
    # хук
    H_ = E.HOOK
    t_big = T.out(*H_['big_at']) + E.TEXT_DELAY; t_it = T.out(*H_['italic_at']) + E.TEXT_DELAY; t_sm = T.out(*H_['small_at']) + E.TEXT_DELAY
    hook_end = max(p['T1'] for p in T.pieces if p['clip'] == H_['small_at'][0])
    hook = [text_el(F, 'Inter', 'Black', 140, H_['big'], RED, t_big, 540, 548, maxw=880),
            text_el(F, 'PlayfairItalic', 'Bold Italic', 165, H_['italic'], BLACK, t_it, 540, 680)]
    pill_f = F.get('Inter', 50, 'ExtraBold'); pw = int(pill_f.getlength(H_['small'])) + 70
    pill = rrect((pw, 86), 43, RED); ImageDraw.Draw(pill).text((pw // 2, 43), H_['small'], font=pill_f, fill=WHITE, anchor='mm')
    hook.append(El(pill, 540 - pw / 2, 348, t_sm))
    sfx_ev += [(t_big, 'pop')]
    # CTA логотипі
    cta = [p for p in T.pieces if p['kind'] == 'cam'][-1]
    lg = A['logo'].copy(); lg.thumbnail((620, 200), Image.LANCZOS)
    card = rrect((lg.width + 80, lg.height + 60), 28, WHITE); card.alpha_composite(lg, (40, 30))
    t_logo = sh('Sanroom', cta['clip'])
    cta_el = El(card, 540 - card.width / 2, 262, t_logo); sfx_ev.append((t_logo, 'pop'))
    subs = subtitle_groups(T, E, F)
    # аудио
    wav = out_mp4 + '.wav'
    if test_frames is None:
        info = audio.build(edit, S, sfx_ev, wav); print('audio', info, flush=True)
    # видео сегменттері
    segs = []
    for p in T.pieces:
        if p['kind'] == 'cam': segs.append(dict(kind='cam', clip=p['clip'], a=p['a'], T0=p['T0'], T1=p['T1'], zoom=p['zoom']))
    for sc in scenes:
        if sc['kind'] == 'broll': segs.append(dict(kind='cam', clip=sc['src'], a=sc['a'], T0=sc['T0'], T1=sc['T1'], zoom=1.0))
        else: segs.append(dict(kind='anim', sc=sc, T0=sc['T0'], T1=sc['T1']))
    segs.sort(key=lambda s: s['T0'])
    N = int(round(T.dur * FPS))
    frames = range(N) if test_frames is None else test_frames
    enc = None
    if test_frames is None:
        enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                                '-i', wav, '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p',
                                '-profile:v', 'high', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
                                '-c:a', 'aac', '-b:a', '320k', '-ar', '48000', '-shortest', '-movflags', '+faststart', out_mp4], stdin=subprocess.PIPE)
    cur = None; gen = None; last = None; outs = {}
    for k in frames:
        Tm = k / FPS
        sg = next(s for s in segs if s['T0'] - 1e-6 <= Tm < s['T1'] + 1e-6)
        if sg['kind'] == 'cam':
            if cur is not sg or (test_frames is not None):
                c = sg['clip']; src = f"{S}/{E.SRC.get(c, 'dl2')}/{c}.MOV"
                gp = vio.grade_params(src, f'{S}/grade/{c}.json')
                vf = vio.geom(sg['zoom'], E.CROP_Y.get(c, 0.42)) + ',' + vio.grade_vf(gp)
                off = Tm - sg['T0'] if test_frames is not None else 0
                gen = vio.raw_frames(src, sg['a'] + off, sg['T1'] - sg['T0'] - off + 0.2, vf); cur = sg; last = None
            fr = next(gen, None)
            if fr is None: fr = last
            last = fr
            base = Image.fromarray(fr).convert('RGBA')
            if sg['clip'] in (H_['big_at'][0], H_['small_at'][0]) and Tm >= t_big - 0.2 and Tm < hook_end:
                for e in hook: e.draw(base, Tm)
                mp = f'{S}/masks/{k:05d}.png'
                if os.path.exists(mp):
                    m = Image.open(mp)
                    base = Image.composite(Image.fromarray(fr).convert('RGBA'), base, m)
            if sg['clip'] == cta['clip'] and sg['T0'] == cta['T0']: cta_el.draw(base, Tm)
        else:
            cur = sg; sc = sg['sc']
            base = Image.new('RGBA', (W, H), sc['bg'] + (255,))
            for e in sc['els']: e.draw(base, Tm)
        draw_subs(base, subs, Tm)
        rgb = base.convert('RGB')
        if enc: enc.stdin.write(rgb.tobytes())
        else: outs[k] = rgb
        if enc and k % 90 == 0: print('frame', k, '/', N, flush=True)
    if enc: enc.stdin.close(); enc.wait(); print('wrote', out_mp4)
    return outs, sfx_ev, subs, scenes

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])

# Reels рендері (v2): cam/VO кесінділер, хук (адам маскасының артында), сөзден-сөзге субтитр (Soyuz Grotesk),
# дүкен кадры үстіндегі ақ/қызыл карточкалар, тұрақты логотип, астыңғы қара градиент.
# Тек таза кесу; кадр зумы тұрақты (1,0 / 1,2); экрандағы сөз = сөз уақыты + TEXT_DELAY.
import sys, os, re, math, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import timeline as tl, vio, audio
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
SAFE = (96, 232, 984, 1393)
RED = (208, 40, 36); GOLD = (255, 193, 37); BLACK = (17, 17, 17); WHITE = (255, 255, 255); GREY = (120, 120, 120)

FILES = {'Inter': 'Inter.ttf', 'PlayfairItalic': 'PlayfairItalic.ttf', 'Soyuz': 'SoyuzGrotesk.otf', 'Montserrat': 'MontserratBlack.otf'}
class Fonts:
    def __init__(self, d): self.d = d; self.c = {}
    def get(self, fam, size, var=None):
        k = (fam, size, var)
        if k not in self.c:
            f = ImageFont.truetype(os.path.join(self.d, FILES[fam]), size)
            if var: f.set_variation_by_name(var)
            self.c[k] = f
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

def card(x, y, w, h, r=40):
    return rrect((w, h), r, WHITE)

def rounded_img(path, w, r=28):
    im = Image.open(path).convert('RGBA'); h = int(im.height * w / im.width)
    im = im.resize((w, h), Image.LANCZOS)
    m = Image.new('L', (w, h), 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), r, fill=255)
    im.putalpha(m); return im

# ───────────────────────── сахналар (дүкен кадры үстінде карточка) ─────────────────────────
def scene_rules(F, s, sh, A):
    els = [El(card(96, 390, 888, 620), 96, 390, s),
           text_el(F, 'Inter', 'Black', 140, 'ҚАТЫСУ', BLACK, sh('Қатысу'), 540, 575, maxw=800),
           text_el(F, 'Inter', 'Black', 140, 'ШАРТТАРЫ', RED, sh('шарттары'), 540, 745, maxw=800)]
    els += row_els(F, [('өте', 'PlayfairItalic', 'Bold Italic', 140, BLACK, sh('өте')),
                       ('оңай', 'PlayfairItalic', 'Bold Italic', 140, BLACK, sh('оңай'))], 925, maxw=800)
    return els, [(s, 'pop')]

def scene_receipt(F, s, sh, A):
    els = []; Y = 390
    rc = Image.new('RGBA', (740, 740), (0, 0, 0, 0)); d = ImageDraw.Draw(rc)
    zig = [(0, 0), (740, 0), (740, 700)]
    for i in range(20): zig += [(740 - i * 37 - 18.5, 735), (740 - (i + 1) * 37, 700)]
    d.polygon(zig, fill=WHITE)
    for y in (180, 545):
        for x in range(40, 700, 28): d.line((x, y, x + 14, y), fill=(200, 200, 200), width=3)
    lg = A['logo'].copy(); lg.thumbnail((400, 120), Image.LANCZOS); rc.alpha_composite(lg, ((740 - lg.width) // 2, 40))
    els.append(El(rc, 170, Y, s))
    f = F.get('Inter', 150, 'Black'); w1 = f.getlength('50 000 '); w2 = f.getlength('₸'); x0 = 540 - (w1 + w2) / 2
    els.append(text_el(F, 'Inter', 'Black', 150, '50 000', RED, sh('50 000'), x=x0, base_y=Y + 365))
    els.append(text_el(F, 'Inter', 'Black', 150, '₸', RED, sh('теңгеден'), x=x0 + w1, base_y=Y + 365))
    els.append(text_el(F, 'PlayfairItalic', 'Bold Italic', 120, 'жоғары', BLACK, sh('жоғары'), 540, Y + 495))
    els += row_els(F, [('сауда', 'Inter', 'Bold', 74, BLACK, sh('сауда')), ('жасау', 'Inter', 'Bold', 74, BLACK, sh('жасау'))], Y + 645)
    return els, [(s, 'pop')]

def ig_glyph(sz, col):
    im = Image.new('RGBA', (sz, sz), (0, 0, 0, 0)); d = ImageDraw.Draw(im); w = max(3, sz // 11)
    d.rounded_rectangle((w, w, sz - w, sz - w), sz // 4, outline=col, width=w)
    c = sz // 2; r = sz // 5; d.ellipse((c - r, c - r, c + r, c + r), outline=col, width=w)
    d.ellipse((sz - w * 3.4, w * 2.2, sz - w * 2.2, w * 3.4), fill=col); return im

def chip(F, text, fg, bg, glyph=None):
    f = F.get('Inter', 40, 'Bold'); gw = 52 if glyph else 0
    w = int(f.getlength(text)) + 56 + gw; c = rrect((w, 68), 34, bg)
    if glyph: c.alpha_composite(ig_glyph(40, fg), (24, 14))
    ImageDraw.Draw(c).text((28 + gw, 34), text, font=f, fill=fg, anchor='lm'); return c

def scene_profile(F, s, sh, A):
    els = []; CW = 888; k = CW / 1320
    ig = rounded_img(A['card_ig'], CW); tt = rounded_img(A['card_tt'], CW)
    t_ig, t_tt, t_b = sh('Instagram'), sh('TikTok'), sh('тіркелу')
    els += [El(chip(F, 'Instagram', WHITE, RED, True), 96, 400, t_ig), El(ig, 96, 482, t_ig)]
    y_tt = 482 + ig.height + 50
    els += [El(chip(F, 'TikTok', WHITE, BLACK), 96, y_tt - 82, t_tt), El(tt, 96, y_tt, t_tt)]
    ev = [(t_ig, 'pop'), (t_tt, 'pop')]
    for (x0, y0, x1, y1), Y0, r, t in (((803, 64, 1283, 159), 482, 18, t_b + 0.35), ((1008, 88, 1271, 183), y_tt, 47, t_b + 0.75)):
        w, h = int((x1 - x0) * k) + 2, int((y1 - y0) * k) + 2
        b = rrect((w, h), int(r * k), (239, 239, 239))
        ImageDraw.Draw(b).text((w // 2, h // 2), '✓ Подписки', font=fit(F, 'Inter', 'Bold', '✓ Подписки', w - 24, 34), fill=BLACK, anchor='mm')
        els.append(El(b, 96 + x0 * k - 1, Y0 + y0 * k - 1, t, pop=False)); ev.append((t, 'click'))
    return els, ev

class Check(El):
    def __init__(self, t0, t1, cy=545, R0=130):
        super().__init__(None, 0, 0, t0); self.t1 = t1; self.cy = cy; self.R0 = R0
    def draw(self, base, T):
        if T < self.t: return
        k = ease((T - self.t) / 0.15); R = int(self.R0 * (0.86 + 0.14 * k)); cx, cy = 540, self.cy
        d = ImageDraw.Draw(base); d.ellipse((cx - R, cy - R, cx + R, cy + R), fill=RED)
        if T >= self.t1:
            p = min(1, (T - self.t1) / 0.3); u = self.R0 / 150
            a, b, c = [(cx + x * u, cy + y * u) for x, y in ((-70, 5), (-18, 58), (78, -52))]
            s1 = min(1, p * 2.2); q = (a[0] + (b[0] - a[0]) * s1, a[1] + (b[1] - a[1]) * s1); d.line([a, q], fill=WHITE, width=int(30 * u))
            if p > 0.45:
                s2 = (p - 0.45) / 0.55; r = (b[0] + (c[0] - b[0]) * s2, b[1] + (c[1] - b[1]) * s2)
                d.line([b, r], fill=WHITE, width=int(30 * u)); e = 15 * u; d.ellipse((b[0] - e, b[1] - e, b[0] + e, b[1] + e), fill=WHITE)

def scene_check(F, s, sh, A):
    els = [El(card(96, 380, 888, 760), 96, 380, sh('Осымен')), Check(sh('Осымен'), sh('болды'))]
    els += row_els(F, [('ҰТЫС', 'Inter', 'Black', 96, BLACK, sh('ұтыс', 'IMG_3062')), ('ОЙЫНЫНА', 'Inter', 'Black', 96, BLACK, sh('ойынына'))], 820, maxw=800)
    els += row_els(F, [('автоматты', 'PlayfairItalic', 'Bold Italic', 110, RED, sh('автоматты')), ('түрде', 'PlayfairItalic', 'Bold Italic', 110, RED, sh('түрде'))], 955, maxw=800)
    els.append(text_el(F, 'Inter', 'Black', 104, 'ҚАТЫСАСЫЗ', BLACK, sh('қатысасыз'), 540, 1085, maxw=800))
    return els, [(sh('Осымен'), 'pop'), (sh('болды'), 'ding')]

def gift(sz=360):
    im = Image.new('RGBA', (sz, sz), (0, 0, 0, 0)); d = ImageDraw.Draw(im); u = sz / 360
    d.rectangle((40*u, 150*u, 320*u, 350*u), fill=RED); d.rectangle((25*u, 100*u, 335*u, 160*u), fill=(176, 26, 24))
    d.rectangle((160*u, 100*u, 200*u, 350*u), fill=GOLD); d.rectangle((25*u, 115*u, 335*u, 145*u), fill=GOLD)
    d.ellipse((85*u, 30*u, 180*u, 105*u), outline=GOLD, width=int(18*u)); d.ellipse((180*u, 30*u, 275*u, 105*u), outline=GOLD, width=int(18*u))
    return im

def scene_prizes(F, s, sh, A):
    els = [El(card(96, 390, 888, 640), 96, 390, s), El(gift(340), 540 - 170, 420, s),
           text_el(F, 'Inter', 'Black', 130, 'ЖҮЛДЕЛЕРІМІЗ', RED, sh('жүлделеріміз'), 540, 945, maxw=800)]
    return els, [(s, 'pop')]

def scene_ticket(F, s, sh, A):
    tk = Image.new('RGBA', (860, 480), (0, 0, 0, 0)); d = ImageDraw.Draw(tk)
    d.rounded_rectangle((0, 0, 859, 479), 34, fill=RED)
    for x in (0, 859): d.ellipse((x - 42, 240 - 42, x + 42, 240 + 42), fill=(0, 0, 0, 0))
    for y in range(30, 460, 30): d.line((655, y, 655, y + 14), fill=WHITE, width=4)
    f = fit(F, 'Inter', 'Black', 'ҰТЫС ОЙЫНЫ', 560, 92); d.text((330, 200), 'ҰТЫС ОЙЫНЫ', font=f, fill=WHITE, anchor='mm')
    d.text((330, 300), '6 – 25 ЖЕЛТОҚСАН', font=F.get('Inter', 44, 'Bold'), fill=WHITE, anchor='mm')
    g = gift(150); a = np.asarray(g).copy(); m = a[..., 3] > 0; a[m, :3] = 255; tk.alpha_composite(Image.fromarray(a), (682, 165))
    t_b = sh('бағыңызды')
    els = [El(tk, 110, 390, s)]   # v3: «бағыңызды» карточкасы алынды
    return els, [(s, 'pop')]

SCENE_FN = dict(rules=scene_rules, receipt=scene_receipt, profile=scene_profile, check=scene_check, prizes=scene_prizes, ticket=scene_ticket)

# ───────────────────────── субтитр ─────────────────────────
SUB = dict(fam='Soyuz', size=58, key=68, stroke=4)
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
            sz = SUB['key'] if w['key'] else SUB['size']
            # Soyuz-да латын бас әріптері жоқ (unicase) → латын сөздері Montserrat Black-пен (SANROOM, Instagram, TikTok, Ariston)
            f = F.get('Montserrat', int(sz * 0.9)) if re.search('[A-Za-z]', w['text']) else F.get(SUB['fam'], sz)
            im, off, adv = sprite(w['text'], f, GOLD if w['key'] else WHITE, SUB['stroke'], BLACK)
            items.append(dict(w=w, im=im, off=off, adv=adv, sp=f.getlength(' ')))
        lines, line, lw = [], [], 0
        for it in items:
            add = it['adv'] + (it['sp'] if line else 0)
            if line and lw + add > SAFE[2] - SAFE[0] - 40: lines.append(line); line, lw = [], 0; add = it['adv']
            line.append(it); lw += add
        lines.append(line)
        base = {1: [1318], 2: [1240, 1318], 3: [1162, 1240, 1318]}[len(lines)]
        for li, ln in enumerate(lines):
            tw = sum(i['adv'] for i in ln) + sum(i['sp'] for i in ln[1:]); x = 540 - tw / 2
            for k, it in enumerate(ln):
                if k: x += it['sp']
                it['x'] = x + it['off'][0]; it['y'] = base[li] + it['off'][1]; x += it['adv']
                assert SAFE[0] - 8 <= it['x'] and it['x'] + it['im'].width <= SAFE[2] + 8, it['w']['text']
                assert it['y'] >= SAFE[1] and it['y'] + it['im'].height <= SAFE[3] + 8, it['w']['text']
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

def bottom_gradient(y0=1000, amax=0.8):
    a = np.zeros((H, W), np.float32); y = np.arange(y0, H); u = (y - y0) / (H - y0)
    a[y0:] = (u * u * (3 - 2 * u))[:, None] * amax
    g = np.zeros((H, W, 4), np.uint8); g[..., 3] = (a * 255).astype(np.uint8)
    return Image.fromarray(g, 'RGBA')

def top_logo(path, w=300):
    lg = Image.open(path).convert('RGBA'); lg = lg.crop(lg.getbbox())
    return lg.resize((w, int(lg.height * w / lg.width)), Image.LANCZOS)   # v3: фонсыз

# ───────────────────────── негізгі ─────────────────────────
def main(edit, S, out_mp4, test_frames=None):
    E = tl.load(edit); T = tl.TL(E); F = Fonts(f'{S}/fonts')
    A = dict(logo=Image.open(f'{S}/logo_hq.png').convert('RGBA'), card_ig=f'{S}/card_ig.jpg', card_tt=f'{S}/card_tt.jpg')
    A['logo'] = A['logo'].crop(A['logo'].getbbox())
    widx = {}
    for w in T.words: widx.setdefault(w['text'], []).append((w['clip'], w['show']))
    def sh(word, clip=None): return [t for cc, t in widx[word] if clip is None or cc == clip][0]
    vo_T0 = min(p['T0'] for p in T.pieces if p['kind'] == 'vo'); vo_T1 = max(p['T1'] for p in T.pieces if p['kind'] == 'vo')
    scenes = []
    for i, (anchor, kind, name, a, bg, bga) in enumerate(E.SCENES):
        t0 = vo_T0 if i == 0 else T.out(*anchor)
        t1 = T.out(*E.SCENES[i + 1][0]) if i + 1 < len(E.SCENES) else vo_T1
        sc = dict(kind=kind, name=name, T0=t0, T1=t1, clip=name if kind == 'broll' else bg, a=a if kind == 'broll' else bga)
        scenes.append(sc)
    sfx_ev = []
    for sc in scenes:
        if sc['kind'] == 'anim':
            sc['els'], ev = SCENE_FN[sc['name']](F, sc['T0'], sh, A); sfx_ev += ev
    # хук
    H_ = E.HOOK
    t_big = T.out(*H_['big_at']) + E.TEXT_DELAY; t_it = T.out(*H_['italic_at']) + E.TEXT_DELAY; t_sm = T.out(*H_['small_at']) + E.TEXT_DELAY
    hook_end = max(p['T1'] for p in T.pieces if p['clip'] == H_['small_at'][0])
    hook = [text_el(F, 'Inter', 'Black', 140, H_['big'], RED, t_big, 540, 548, maxw=880),
            text_el(F, 'PlayfairItalic', 'Bold Italic', 165, H_['italic'], BLACK, t_it, 540, 682)]
    pill_f = F.get('Inter', 42, 'ExtraBold'); pw = int(pill_f.getlength(H_['small'])) + 60
    pill = rrect((pw, 70), 35, RED); ImageDraw.Draw(pill).text((pw // 2, 35), H_['small'], font=pill_f, fill=WHITE, anchor='mm')
    hook.append(El(pill, 540 - pw / 2, 364, t_sm))
    sfx_ev += [(t_big, 'pop'), (t_it, 'jingle'), (t_sm, 'pop'), (sh('50 000'), 'kaching'), (sh('Жаңа'), 'jingle')]
    for i, sc in enumerate(scenes):
        if sc['kind'] != 'broll': continue
        if E.SCENES[i][0] == ('IMG_3062', 12.97): sfx_ev.append((sh('жүлделеріміз'), 'sparkle'))
        else: sfx_ev.append((max(0, sc['T0'] - 0.12), 'whoosh'))
    cta_T = [p for p in T.pieces if p['kind'] == 'cam'][-1]['T0']
    # v4: блоктар арасы жеңіл push-ауысу (1→2→боди→CTA), 0,30 с, блюр/зум жоқ
    TRANS = [p['T0'] for p in T.pieces[1:] if p['kind'] == 'cam' or p['T0'] == vo_T0]
    TD = 0.30
    sfx_ev = [e for e in sfx_ev if not (e[1] == 'whoosh' and any(abs(e[0] + 0.12 - b) < 0.05 for b in TRANS))]
    sfx_ev += [(b - 0.17, 'whoosh') for b in TRANS]
    # v4: сандар және сөйлем соңы
    sfx_ev += [(sh('6-шы'), 'num'), (sh('25-ші'), 'num'), (sh('50 000'), 'num')]
    sfx_ev = [(t, k) if k != 'kaching' else (sh('теңгеден'), k) for t, k in sfx_ev]
    def w_end(text, clip=None):
        ws = [w for w in T.words if w['text'] == text and (clip is None or w['clip'] == clip)][0]; i = T.words.index(ws)
        nxt = T.words[i + 1]['T'] if i + 1 < len(T.words) else T.dur
        return min(nxt, ws['T'] + 0.6) + 0.02
    sfx_ev = [e for e in sfx_ev if not (e[1] == 'pop' and abs(e[0] - t_sm) < 0.01)]   # pill: тек «num»
    sfx_ev += [(w_end('достар!'), 'pop'), (w_end('оңай'), 'pop'), (w_end('қатысасыз'), 'success'),
               (sh('алыңыз') - 0.05, 'chime')]
    # v5: қосымша SFX — хукқа riser+impact, IG/TikTok хабарлама, карточка мәтіндеріне tick, сыйлықтарға sparkle
    sfx_ev = [e for e in sfx_ev if not (e[1] == 'pop' and (abs(e[0] - t_big) < 0.01 or abs(e[0] - sh('Instagram')) < 0.01 or abs(e[0] - sh('TikTok')) < 0.01))]
    sfx_ev += [(t_big - 1.1, 'riser'), (t_big, 'impact'), (sh('Instagram'), 'ping'), (sh('TikTok'), 'ping'),
               (sh('жоғары'), 'tick'), (sh('сауда'), 'tick'), (sh('ойынына'), 'tick'), (sh('автоматты'), 'tick'),
               (w_end('сыйлықтар'), 'sparkle'), (sh('бағыңызды'), 'tick')]
    sfx_ev.sort()
    sfx_ev.sort()
    logo = top_logo(f'{S}/logo_v3.png'); logo_xy = (540 - logo.width // 2, 250)
    grad = bottom_gradient()
    subs = subtitle_groups(T, E, F)
    wav = out_mp4 + '.wav'
    if test_frames is None:
        info = audio.build(edit, S, sfx_ev, wav, sections=(vo_T0, cta_T)); print('audio', info, flush=True)
    segs = []
    for p in T.pieces:
        if p['kind'] == 'cam': segs.append(dict(kind='cam', clip=p['clip'], a=p['a'], T0=p['T0'], T1=p['T1'], zoom=p['zoom']))
    for sc in scenes:
        segs.append(dict(kind=sc['kind'], clip=sc['clip'], a=sc['a'], T0=sc['T0'], T1=sc['T1'], zoom=1.0, sc=sc))
    segs.sort(key=lambda s: s['T0'])
    N = int(round(T.dur * FPS))
    frames = range(N) if test_frames is None else test_frames
    enc = None
    if test_frames is None:
        enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                                '-i', wav, '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p',
                                '-profile:v', 'high', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
                                '-c:a', 'aac', '-b:a', '320k', '-ar', '48000', '-shortest', '-movflags', '+faststart', out_mp4], stdin=subprocess.PIPE)
    def vf_for(sg):
        c = sg['clip']; src = f"{S}/{E.SRC.get(c, 'dl2')}/{c}.MOV"
        gp = vio.grade_params(src, f'{S}/grade/{c}.json')
        vf = vio.geom(sg['zoom'], E.CROP_Y.get(c, 0.42)) + ',' + vio.grade_vf(gp) + vio.ENHANCE
        if sg['kind'] == 'anim': vf += ',eq=brightness=-0.06:saturation=0.9'   # карточка алдыңғы планда оқылу үшін фон сәл күңгірт
        return src, vf
    hook_clips = (H_['big_at'][0], H_['small_at'][0])
    def seg_at(t): return next(s for s in segs if s['T0'] - 1e-6 <= t < s['T1'] + 1e-6)
    def layer(sg, Tm, hook_on):
        src, vf = vf_for(sg)
        fr = next(vio.raw_frames(src, max(0.0, sg['a'] + Tm - sg['T0']), 0.15, vf), None)
        if fr is None: fr = next(vio.raw_frames(src, max(0.0, sg['a'] + Tm - sg['T0'] - 0.3), 0.15, vf))
        im = Image.fromarray(fr).convert('RGBA')
        if hook_on and Tm >= t_big - 0.2:
            for e in hook: e.draw(im, Tm)
        if sg['kind'] == 'anim':
            for e in sg['sc']['els']: e.draw(im, Tm)
        return im
    cur = None; gen = None; last = None; outs = {}
    for k in frames:
        Tm = k / FPS
        sg = seg_at(Tm)
        tb = next((b for b in TRANS if b - TD / 2 <= Tm < b + TD / 2), None)
        if tb is not None:
            so, si = seg_at(tb - 1e-3), seg_at(tb + 1e-3)
            both = so['kind'] == 'cam' and si['kind'] == 'cam' and so['clip'] in hook_clips and si['clip'] in hook_clips
            lo = layer(so, Tm, so['kind'] == 'cam' and so['clip'] in hook_clips and not both)
            li = layer(si, Tm, si['kind'] == 'cam' and si['clip'] in hook_clips and not both)
            x = (Tm - (tb - TD / 2)) / TD; pp = x * x * (3 - 2 * x)
            base = Image.new('RGBA', (W, H), (0, 0, 0, 255))
            base.paste(li, (int(round((1 - pp) * W)), 0))
            if pp < 1: base.paste(lo.crop((int(round(pp * W)), 0, W, H)), (0, 0))
            if both:
                for e in hook: e.draw(base, Tm)
            cur = None
        else:
            if cur is not sg or test_frames is not None:
                src, vf = vf_for(sg)
                off = max(0.0, Tm - sg['T0'])
                gen = vio.raw_frames(src, sg['a'] + off, sg['T1'] - sg['T0'] - off + 0.2, vf); cur = sg; last = None
            fr = next(gen, None)
            if fr is None: fr = last
            last = fr
            base = Image.fromarray(fr).convert('RGBA')
            if sg['kind'] == 'cam' and sg['clip'] in hook_clips and t_big - 0.2 <= Tm < hook_end:
                for e in hook: e.draw(base, Tm)
                mp = f'{S}/masks/{k:05d}.png'
                if os.path.exists(mp): base = Image.composite(Image.fromarray(fr).convert('RGBA'), base, Image.open(mp))
            if sg['kind'] == 'anim':
                for e in sg['sc']['els']: e.draw(base, Tm)
        base.alpha_composite(grad)
        base.alpha_composite(logo, logo_xy)
        draw_subs(base, subs, Tm)
        rgb = base.convert('RGB')
        if enc: enc.stdin.write(rgb.tobytes())
        else: outs[k] = rgb
        if enc and k % 90 == 0: print('frame', k, '/', N, flush=True)
    if enc: enc.stdin.close(); enc.wait(); print('wrote', out_mp4)
    return outs, sfx_ev, subs, scenes

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])

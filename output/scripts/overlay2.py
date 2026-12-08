"""Generate a New Year overlay (snow, garland, sparkles, titles) as raw RGBA frames on stdout."""
import sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1080, 1920, 30
DUR = float(sys.argv[1])
N = int(round(DUR * FPS))
rng = np.random.default_rng(2027)
FONT = '/usr/share/fonts/opentype/inter/Inter-Black.otf'
FONT2 = '/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf'

def soft_dot(r, blur, alpha=255, color=(255, 255, 255)):
    s = int(r * 2 + blur * 4 + 4)
    im = Image.new('RGBA', (s, s), color + (0,))
    m = Image.new('L', (s, s), 0)
    ImageDraw.Draw(m).ellipse((s/2 - r, s/2 - r, s/2 + r, s/2 + r), fill=alpha)
    if blur: m = m.filter(ImageFilter.GaussianBlur(blur))
    im.putalpha(m)
    return im

# --- snow: 3 parallax layers
flakes = []
for layer, (cnt, rmin, rmax, vmin, vmax, blur, a) in enumerate([
        (140, 2, 4, 60, 110, 0.8, 170), (90, 4, 7, 120, 200, 1.2, 210), (28, 9, 14, 230, 330, 3.5, 150)]):
    for _ in range(cnt):
        r = rng.uniform(rmin, rmax)
        flakes.append(dict(spr=soft_dot(r, blur, a), x=rng.uniform(0, W), y=rng.uniform(-H, H),
                           v=rng.uniform(vmin, vmax), sw=rng.uniform(15, 45), f=rng.uniform(.2, .6),
                           ph=rng.uniform(0, 6.28)))

# --- garland: two catenary strands at top
COLS = [(255, 60, 60), (255, 200, 40), (60, 220, 90), (70, 150, 255), (255, 120, 220)]
wire = Image.new('RGBA', (W, H), (0, 0, 0, 0))
wd = ImageDraw.Draw(wire)
bulbs = []
for (x0, x1, sag, y0) in [(-40, 560, 70, 18), (520, 1120, 70, 18)]:
    pts = []
    for i in range(61):
        t = i / 60; x = x0 + (x1 - x0) * t; y = y0 + sag * 4 * t * (1 - t)
        pts.append((x, y))
    wd.line(pts, fill=(25, 45, 25, 230), width=4)
    for i in range(3, 60, 5):
        x, y = pts[i]
        bulbs.append((x, y + 12, COLS[len(bulbs) % len(COLS)], rng.uniform(0, 6.28), rng.uniform(2, 4)))
glow = {c: soft_dot(16, 10, 255, c) for c in COLS}
core = {c: soft_dot(7, 1, 255, tuple(min(255, v + 90) for v in c)) for c in COLS}
cap = soft_dot(4, 0, 255, (60, 60, 60))

# --- sparkles (4-point stars)
def star(size, color=(255, 245, 200)):
    s = size * 2 + 8
    m = Image.new('L', (s, s), 0); d = ImageDraw.Draw(m); c = s / 2
    d.polygon([(c, c - size), (c + size * .18, c - size * .18), (c + size, c), (c + size * .18, c + size * .18),
               (c, c + size), (c - size * .18, c + size * .18), (c - size, c), (c - size * .18, c - size * .18)], fill=255)
    m = m.filter(ImageFilter.GaussianBlur(1))
    im = Image.new('RGBA', (s, s), color + (0,)); im.putalpha(m); return im
sparks = [dict(spr=star(int(rng.uniform(14, 30))), x=rng.uniform(40, W - 40), y=rng.uniform(150, H - 200),
               t0=rng.uniform(0, DUR), len=rng.uniform(0.8, 1.6)) for _ in range(26)]

# --- titles
def title(lines, sizes, colors, stroke=(120, 10, 20)):
    pad = 60
    fonts = [ImageFont.truetype(FONT if i == 0 else FONT2, s) for i, s in enumerate(sizes)]
    boxes = [f.getbbox(t, stroke_width=6) for f, t in zip(fonts, lines)]
    hgt = sum(b[3] - b[1] for b in boxes) + 25 * (len(lines) - 1) + pad * 2
    im = Image.new('RGBA', (W, hgt), (0, 0, 0, 0))
    y = pad
    sh = Image.new('RGBA', im.size, (0, 0, 0, 0)); sd = ImageDraw.Draw(sh)
    gl = Image.new('RGBA', im.size, (0, 0, 0, 0)); gd = ImageDraw.Draw(gl)
    td = ImageDraw.Draw(im)
    for f, t, b, col in zip(fonts, lines, boxes, colors):
        w = b[2] - b[0]; x = (W - w) / 2 - b[0]; yy = y - b[1]
        sd.text((x + 6, yy + 8), t, font=f, fill=(0, 0, 0, 170), stroke_width=6, stroke_fill=(0, 0, 0, 170))
        gd.text((x, yy), t, font=f, fill=(255, 215, 120, 255), stroke_width=14, stroke_fill=(255, 200, 90, 255))
        td.text((x, yy), t, font=f, fill=col, stroke_width=6, stroke_fill=stroke)
        y += b[3] - b[1] + 25
    out = Image.alpha_composite(sh.filter(ImageFilter.GaussianBlur(8)), gl.filter(ImageFilter.GaussianBlur(18)))
    return Image.alpha_composite(out, im)

sys.path.insert(0, '/tmp/claude-0/s/058907017341/scratchpad/scripts')
from edl import SUBS, EVENTS

def sub_img(text):
    f = ImageFont.truetype(FONT, 76)
    hl = any(k in text for k in ('30%', 'ТЕГІН', '4+1', '5-сін', '12 айға', 'WhatsApp'))
    return title([text], [76], [(255, 225, 90, 255) if hl else (255, 255, 255, 255)], stroke=(0, 0, 0))

SUB_IMGS = [(a, b, sub_img(t)) for a, b, t in SUBS]

def badge(lines, sizes, fill, txt=(255, 255, 255, 255), w=520, h=300, round_=60):
    im = Image.new('RGBA', (w + 80, h + 80), (0, 0, 0, 0))
    sh = Image.new('RGBA', im.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((44, 50, w + 44, h + 50), round_, fill=(0, 0, 0, 140))
    im = Image.alpha_composite(im, sh.filter(ImageFilter.GaussianBlur(12)))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((40, 40, w + 40, h + 40), round_, fill=fill, outline=(255, 255, 255, 255), width=8)
    y = 40 + (h - sum(sizes) - 10 * (len(sizes) - 1)) / 2
    for t, s in zip(lines, sizes):
        f = ImageFont.truetype(FONT, s); b = f.getbbox(t)
        d.text((40 + (w - (b[2] - b[0])) / 2 - b[0], y - b[1] + (s - (b[3] - b[1])) / 2), t, font=f, fill=txt)
        y += s + 10
    return im

B30 = badge(['-30%', 'ЖЕҢІЛДІК'], [170, 56], (215, 25, 40, 255), w=560, h=330)
B41 = badge(['4+1', 'АКЦИЯ'], [120, 44], (20, 120, 60, 255), w=330, h=230, round_=50)
BWA = badge(['WhatsApp-қа', 'жазыңыз'], [74, 74], (37, 180, 90, 255), w=720, h=250)
T_OUTRO = title(['Жаңа жылыңызбен!', '2027'], [92, 150], [(255, 255, 255, 255), (255, 215, 90, 255)])
T_BRAND = title(['EURO ЖАЛЮЗИ'], [72], [(255, 255, 255, 255)], stroke=(10, 40, 120))
SUB_Y = 1470

def fade(t, a, b, f=0.45):
    if t < a or t > b: return 0.0
    return min(1, (t - a) / f, (b - t) / f)

def with_alpha(im, k):
    if k >= 0.999: return im
    r = im.copy(); a = r.getchannel('A').point(lambda v: int(v * k)); r.putalpha(a); return r

out = sys.stdout.buffer
for n in range(N):
    t = n / FPS
    fr = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    for fl in flakes:
        y = (fl['y'] + fl['v'] * t) % (H + 80) - 40
        x = (fl['x'] + fl['sw'] * math.sin(2 * math.pi * fl['f'] * t + fl['ph'])) % W
        s = fl['spr']; fr.alpha_composite(s, (int(x - s.width / 2), int(y - s.height / 2)))
    for sp in sparks:
        p = ((t - sp['t0']) % 2.6) / sp['len']
        if p < 1:
            k = math.sin(math.pi * p)
            s = sp['spr'].resize((max(2, int(sp['spr'].width * (0.4 + .6 * k))),) * 2)
            fr.alpha_composite(with_alpha(s, k), (int(sp['x'] - s.width / 2), int(sp['y'] - s.height / 2)))
    fr.alpha_composite(wire)
    for (x, y, c, ph, sp) in bulbs:
        k = 0.55 + 0.45 * math.sin(sp * t + ph)
        g = glow[c]; fr.alpha_composite(with_alpha(g, k), (int(x - g.width / 2), int(y - g.height / 2)))
        cc = core[c]; fr.alpha_composite(with_alpha(cc, 0.6 + 0.4 * k), (int(x - cc.width / 2), int(y - cc.height / 2)))
        fr.alpha_composite(cap, (int(x - cap.width / 2), int(y - 14)))
    for a, b, im in SUB_IMGS:
        if a <= t < b:
            k = min(1, (t - a) / 0.08)
            sc = 0.85 + 0.15 * k
            s = im.resize((int(im.width * sc), int(im.height * sc)))
            fr.alpha_composite(s, ((W - s.width) // 2, SUB_Y - s.height // 2))
    def pop(img, ev, x, y, wob=True):
        a, b = EVENTS[ev]; k = fade(t, a, b, 0.25)
        if k <= 0: return
        sc = (0.6 + 0.4 * k) * (1 + (0.04 * math.sin(2 * math.pi * 1.6 * (t - a)) if wob else 0))
        s = img.resize((int(img.width * sc), int(img.height * sc)))
        fr.alpha_composite(with_alpha(s, k), (int(x - s.width / 2), int(y - s.height / 2)))
    pop(B30, 'badge30', W / 2, 520)
    pop(B41, 'badge41', 870, 330)
    pop(BWA, 'whatsapp', W / 2, 1180)
    pop(T_OUTRO, 'endcard', W / 2, 1300, wob=False)
    pop(T_BRAND, 'endcard', W / 2, 1520, wob=False)
    out.write(fr.tobytes())

"""New Year overlay v3: light snow, garland, sparkles, bottom gradient, subtitles, badges (raw RGBA to stdout)."""
import sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
sys.path.insert(0, '/tmp/claude-0/s/058907017341/scratchpad/v2/scripts')
from edl import SUBS, EVENTS

W, H, FPS = 1080, 1920, 30
DUR = float(sys.argv[1])
N = int(round(DUR * FPS))
rng = np.random.default_rng(2027)
FD = '/tmp/claude-0/s/058907017341/scratchpad/fonts/node_modules/@expo-google-fonts/'
F_SUB = FD + 'open-sans/800ExtraBold/OpenSans_800ExtraBold.ttf'
F_RUBIK = FD + 'rubik/900Black/Rubik_900Black.ttf'
F_RUBIK_B = FD + 'rubik/700Bold/Rubik_700Bold.ttf'
F_OSWALD = FD + 'oswald/700Bold/Oswald_700Bold.ttf'
F_SEYMOUR = FD + 'seymour-one/400Regular/SeymourOne_400Regular.ttf'

def soft_dot(r, blur, alpha=255, color=(255, 255, 255)):
    s = int(r * 2 + blur * 4 + 4)
    im = Image.new('RGBA', (s, s), color + (0,))
    m = Image.new('L', (s, s), 0)
    ImageDraw.Draw(m).ellipse((s/2 - r, s/2 - r, s/2 + r, s/2 + r), fill=alpha)
    if blur: m = m.filter(ImageFilter.GaussianBlur(blur))
    im.putalpha(m)
    return im

# --- light snow (about a third of the previous amount)
flakes = []
for (cnt, rmin, rmax, vmin, vmax, blur, a) in [
        (55, 2, 4, 60, 110, 0.8, 150), (30, 4, 6, 120, 190, 1.2, 190), (7, 8, 12, 230, 320, 3.5, 120)]:
    for _ in range(cnt):
        r = rng.uniform(rmin, rmax)
        flakes.append(dict(spr=soft_dot(r, blur, a), x=rng.uniform(0, W), y=rng.uniform(-H, H),
                           v=rng.uniform(vmin, vmax), sw=rng.uniform(15, 45), f=rng.uniform(.2, .6),
                           ph=rng.uniform(0, 6.28)))

# --- garland
COLS = [(255, 60, 60), (255, 200, 40), (60, 220, 90), (70, 150, 255), (255, 120, 220)]
wire = Image.new('RGBA', (W, H), (0, 0, 0, 0))
wd = ImageDraw.Draw(wire)
bulbs = []
for (x0, x1, sag, y0) in [(-40, 560, 70, 18), (520, 1120, 70, 18)]:
    pts = [(x0 + (x1 - x0) * i / 60, y0 + sag * 4 * (i / 60) * (1 - i / 60)) for i in range(61)]
    wd.line(pts, fill=(25, 45, 25, 230), width=4)
    for i in range(3, 60, 5):
        x, y = pts[i]
        bulbs.append((x, y + 12, COLS[len(bulbs) % len(COLS)], rng.uniform(0, 6.28), rng.uniform(2, 4)))
glow = {c: soft_dot(16, 10, 255, c) for c in COLS}
core = {c: soft_dot(7, 1, 255, tuple(min(255, v + 90) for v in c)) for c in COLS}
cap = soft_dot(4, 0, 255, (60, 60, 60))

# --- bottom gradient (static layer, drawn under everything else)
grad = np.zeros((H, W, 4), np.uint8)
g0 = 1100
ramp = np.clip((np.arange(H) - g0) / (H - g0), 0, 1) ** 1.4 * 175
grad[:, :, 3] = ramp[:, None].astype(np.uint8)
GRAD = Image.fromarray(grad, 'RGBA')

def star(size, color=(255, 245, 200)):
    s = size * 2 + 8
    m = Image.new('L', (s, s), 0); d = ImageDraw.Draw(m); c = s / 2
    d.polygon([(c, c - size), (c + size * .18, c - size * .18), (c + size, c), (c + size * .18, c + size * .18),
               (c, c + size), (c - size * .18, c + size * .18), (c - size, c), (c - size * .18, c - size * .18)], fill=255)
    m = m.filter(ImageFilter.GaussianBlur(1))
    im = Image.new('RGBA', (s, s), color + (0,)); im.putalpha(m); return im
sparks = [dict(spr=star(int(rng.uniform(14, 26))), x=rng.uniform(40, W - 40), y=rng.uniform(150, H - 300),
               t0=rng.uniform(0, DUR), len=rng.uniform(0.8, 1.6)) for _ in range(16)]

def text_img(text, font, size, col, stroke=(0, 0, 0), sw=7, glow_col=None, maxw=860):
    f = ImageFont.truetype(font, size)
    b = f.getbbox(text, stroke_width=sw)
    while b[2] - b[0] > maxw:
        size -= 2; f = ImageFont.truetype(font, size); b = f.getbbox(text, stroke_width=sw)
    pad = 50
    im = Image.new('RGBA', (b[2] - b[0] + pad * 2, b[3] - b[1] + pad * 2), (0, 0, 0, 0))
    x, y = pad - b[0], pad - b[1]
    sh = Image.new('RGBA', im.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).text((x + 5, y + 7), text, font=f, fill=(0, 0, 0, 180), stroke_width=sw, stroke_fill=(0, 0, 0, 180))
    out = sh.filter(ImageFilter.GaussianBlur(7))
    if glow_col:
        gl = Image.new('RGBA', im.size, (0, 0, 0, 0))
        ImageDraw.Draw(gl).text((x, y), text, font=f, fill=glow_col, stroke_width=sw + 8, stroke_fill=glow_col)
        out = Image.alpha_composite(out, gl.filter(ImageFilter.GaussianBlur(16)))
    ImageDraw.Draw(im).text((x, y), text, font=f, fill=col, stroke_width=sw, stroke_fill=stroke)
    return Image.alpha_composite(out, im)

HL = ('30%', 'ТЕГІН', '4+1', '5-шісін', '12 айға', 'WhatsApp', 'Шымкент')
SUB_IMGS = [(a, b, text_img(t, F_SUB, 64, (255, 222, 70, 255) if any(k in t for k in HL) else (255, 255, 255, 255),
                            glow_col=(255, 190, 60, 110) if any(k in t for k in HL) else None))
            for a, b, t in SUBS]

def badge(lines, fill, w, h, radius=60):
    """lines: (text, font, size, color)"""
    im = Image.new('RGBA', (w + 80, h + 80), (0, 0, 0, 0))
    sh = Image.new('RGBA', im.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((44, 52, w + 44, h + 52), radius, fill=(0, 0, 0, 150))
    im = Image.alpha_composite(im, sh.filter(ImageFilter.GaussianBlur(12)))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((40, 40, w + 40, h + 40), radius, fill=fill, outline=(255, 255, 255, 255), width=8)
    # subtle top highlight
    hl = Image.new('RGBA', im.size, (0, 0, 0, 0))
    ImageDraw.Draw(hl).rounded_rectangle((52, 52, w + 28, 40 + h * 0.45), radius - 12, fill=(255, 255, 255, 38))
    im = Image.alpha_composite(im, hl); d = ImageDraw.Draw(im)
    boxes = [ImageFont.truetype(fn, s).getbbox(t) for t, fn, s, _ in lines]
    gap = 14
    tot = sum(b[3] - b[1] for b in boxes) + gap * (len(lines) - 1)
    y = 40 + (h - tot) / 2
    for (t, fn, s, col), b in zip(lines, boxes):
        f = ImageFont.truetype(fn, s)
        d.text((40 + (w - (b[2] - b[0])) / 2 - b[0], y - b[1]), t, font=f, fill=col)
        y += b[3] - b[1] + gap
    return im

WHITE = (255, 255, 255, 255)
B30 = badge([('-30%', F_RUBIK, 116, WHITE), ('ДЕЙІН ЖЕҢІЛДІК', F_RUBIK_B, 34, (255, 235, 160, 255))],
            (215, 25, 40, 255), w=430, h=225, radius=50)
B41 = badge([('4+1', F_SEYMOUR, 80, WHITE), ('АКЦИЯ', F_OSWALD, 42, (255, 235, 160, 255))],
            (25, 95, 205, 255), w=290, h=195, radius=45)
BWA = badge([('WhatsApp-қа жазыңыз', F_OSWALD, 58, WHITE)], (37, 180, 90, 255), w=600, h=115, radius=58)
SUB_Y = 1300   # Reels safe zone: x 96-984, y 232-1393

def fade(t, a, b, f=0.45):
    if t < a or t > b: return 0.0
    return min(1, (t - a) / f, (b - t) / f)

def with_alpha(im, k):
    if k >= 0.999: return im
    r = im.copy(); r.putalpha(r.getchannel('A').point(lambda v: int(v * k))); return r

out = sys.stdout.buffer
for n in range(N):
    t = n / FPS
    fr = GRAD.copy()
    for fl in flakes:
        y = (fl['y'] + fl['v'] * t) % (H + 80) - 40
        x = (fl['x'] + fl['sw'] * math.sin(2 * math.pi * fl['f'] * t + fl['ph'])) % W
        s = fl['spr']; fr.alpha_composite(s, (int(x - s.width / 2), int(y - s.height / 2)))
    for sp in sparks:
        p = ((t - sp['t0']) % 2.8) / sp['len']
        if p < 1:
            k = math.sin(math.pi * p)
            s = sp['spr'].resize((max(2, int(sp['spr'].width * (0.4 + .6 * k))),) * 2)
            fr.alpha_composite(with_alpha(s, k), (int(sp['x'] - s.width / 2), int(sp['y'] - s.height / 2)))
    fr.alpha_composite(wire)
    for (x, y, c, ph, spd) in bulbs:
        k = 0.55 + 0.45 * math.sin(spd * t + ph)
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
        a, b = EVENTS[ev]; k = fade(t, a, b, 0.22)
        if k <= 0: return
        bounce = 1 + 0.12 * math.sin(math.pi * min(1, (t - a) / 0.35)) if t - a < 0.35 else 1
        sc = (0.6 + 0.4 * k) * bounce * (1 + (0.03 * math.sin(2 * math.pi * 1.5 * (t - a)) if wob else 0))
        s = img.resize((int(img.width * sc), int(img.height * sc)))
        fr.alpha_composite(with_alpha(s, k), (int(x - s.width / 2), int(y - s.height / 2)))
    pop(B30, 'badge30', W / 2, 366)     # above the presenter's head
    pop(B41, 'badge41', 806, 352)
    pop(BWA, 'whatsapp', W / 2, 316)
    out.write(fr.tobytes())

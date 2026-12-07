# Стейк видеосының соңына анимация: рахат → табиғат гармониясы → ғарышқа ұшу.
# Қолданылуы: python3 space_anim.py <last.png> <person.png (RGBA)> <out_raw_pipe: ffmpeg арқылы>
# Кадрларды stdout-қа rawvideo (rgb24, 1080x1920, 60fps) ретінде жазады.
import sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates, zoom as ndzoom
from multiprocessing import Pool

W, H, FPS = 1080, 1920, 60
DUR = 7.5
N = int(DUR * FPS)
rng = np.random.default_rng(7)

# ── тайминг ──
T_REVEAL = (0.0, 1.3)     # мейрамхана → табиғат
T_LIFT = (3.4, 5.7)       # көтерілу (камера жоғары)
T_SHRINK = (6.0, 6.95)    # алысқа ұшып, жұлдызға айналу
T_FADE = (7.15, 7.5)

HEAD = (540, 640)

def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)

def ease_io(x):
    x = min(max(x, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * x)

def prog(t, a, b):
    return min(max((t - a) / (b - a), 0.0), 1.0)

def blur_small(img, sigma, f=4):
    """Үлкен сигмамен жылдам бұлыңғырлау (кішірейтіп → бұлыңғыр → үлкейту)."""
    h, w = img.shape[:2]
    small = img[::f, ::f]
    if small.ndim == 3:
        b = gaussian_filter(small, (sigma / f, sigma / f, 0))
        return ndzoom(b, (h / b.shape[0], w / b.shape[1], 1), order=1)[:h, :w]
    b = gaussian_filter(small, sigma / f)
    return ndzoom(b, (h / b.shape[0], w / b.shape[1]), order=1)[:h, :w]

def fbm1d(n, octaves=6, seed=0):
    r = np.random.default_rng(seed)
    out = np.zeros(n)
    amp, freq = 1.0, 4
    for _ in range(octaves):
        pts = r.uniform(-1, 1, freq + 2)
        xs = np.linspace(0, freq, n)
        out += amp * np.interp(xs, np.arange(freq + 2), pts)
        amp *= 0.5
        freq *= 2
    return out

def noise2d(h, w, scale, seed):
    r = np.random.default_rng(seed)
    small = r.random((max(2, h // scale), max(2, w // scale)))
    return ndzoom(gaussian_filter(small, 1.0), (h / small.shape[0], w / small.shape[1]), order=3)[:h, :w]

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

# ───────────────────── статикалық қабаттар ─────────────────────
def build_static(last_path, person_path):
    S = {}
    S['orig'] = np.asarray(Image.open(last_path).convert('RGB').resize((W, H)), np.float32) / 255

    p = np.asarray(Image.open(person_path).convert('RGBA').resize((W, H)), np.float32) / 255
    a = p[..., 3].copy()
    rows = np.where(a.max(axis=1) > 0.5)[0]
    yb = rows.max()
    fade = np.clip((yb - 40 - YY) / 260, 0, 1)          # дененің төменгі жағы жарыққа сіңеді
    a *= fade
    S['p_rgb'] = p[..., :3]
    S['p_a'] = a
    S['p_glow'] = blur_small(a, 40)
    S['p_bottom'] = yb - 160
    S['p_mist'] = np.exp(-(((XX - W / 2) / 460) ** 2 + ((YY - (yb - 150)) / 170) ** 2)).astype(np.float32)

    # аспан
    g = np.clip(YY / 1200, 0, 1)[..., None]
    top = np.array([0.30, 0.55, 0.92]); hor = np.array([1.0, 0.86, 0.62])
    sky = top * (1 - g) + hor * g
    # күн — бастың артында, нимб сияқты
    d = np.hypot(XX - HEAD[0], YY - HEAD[1])
    sky = sky + np.array([1.0, 0.85, 0.5]) * (np.exp(-(d / 520) ** 2) * 0.55)[..., None]
    sky = np.where((d < 170)[..., None], np.array([1.0, 0.97, 0.85]), sky)
    sky = sky + np.array([1.0, 0.95, 0.75]) * (np.exp(-np.maximum(d - 170, 0) / 60) * 0.6)[..., None]
    S['sun_d'] = d
    S['sun_th'] = np.arctan2(YY - HEAD[1], XX - HEAD[0])

    # таулар (алыс → жақын)
    land = sky.copy()
    layers = [
        (1060, 160, np.array([0.55, 0.62, 0.82]), 11, 0.55),
        (1180, 140, np.array([0.36, 0.52, 0.62]), 23, 0.35),
        (1320, 110, np.array([0.30, 0.55, 0.32]), 37, 0.18),
    ]
    for base, amp, col, seed, haze in layers:
        ridge = base - amp * (fbm1d(W, seed=seed) * 0.8 + 0.5)
        m = (YY >= ridge[None, :]).astype(np.float32)
        m = gaussian_filter(m, 1.2)[..., None]
        shade = 1 - 0.25 * np.clip((YY - ridge[None, :]) / 400, 0, 1)[..., None]
        c = col * shade
        c = c * (1 - haze) + hor * haze
        land = land * (1 - m) + c * m
    S['land'] = land

    # шалғын (шөп) — бөлек қабат, желмен тербеледі
    GY = 1380
    gh = H - GY + 120
    grass = Image.new('RGBA', (W, gh), (0, 0, 0, 0))
    dr = ImageDraw.Draw(grass)
    base_fill = Image.new('RGBA', (W, gh), (0, 0, 0, 0))
    bf = np.zeros((gh, W, 4), np.float32)
    gy = np.linspace(0, 1, gh)[:, None]
    bf[..., 0] = 0.22 + 0.08 * (1 - gy); bf[..., 1] = 0.48 + 0.1 * (1 - gy); bf[..., 2] = 0.16
    bf[..., 3] = np.clip((np.arange(gh)[:, None] - 110) / 30, 0, 1) * np.ones((1, W))
    base_fill = Image.fromarray((bf * 255).astype(np.uint8), 'RGBA')
    grass = Image.alpha_composite(grass, base_fill)
    dr = ImageDraw.Draw(grass)
    r = np.random.default_rng(3)
    for i in range(9000):
        y0 = 110 + (r.random() ** 0.7) * (gh - 110)
        x0 = r.uniform(-20, W + 20)
        depth = (y0 - 110) / (gh - 110)
        L = 18 + 90 * depth * r.uniform(0.6, 1.2)
        lean = r.uniform(-0.5, 0.5) * L
        g1 = r.uniform(0.35, 0.75)
        col = (int(255 * (0.18 + 0.25 * g1 * (1 - depth))), int(255 * (0.40 + 0.35 * g1)), int(255 * (0.10 + 0.1 * g1)), 255)
        w_ = max(1, int(1 + 3 * depth))
        dr.line([(x0, y0), (x0 + lean * 0.5, y0 - L * 0.6), (x0 + lean, y0 - L)], fill=col, width=w_)
    for i in range(420):   # гүлдер
        y0 = 140 + r.random() * (gh - 160)
        x0 = r.uniform(0, W)
        depth = (y0 - 110) / (gh - 110)
        rr = 2 + 7 * depth
        col = [(255, 255, 255), (255, 210, 60), (240, 110, 150), (190, 140, 255), (255, 140, 60)][r.integers(5)]
        dr.ellipse([x0 - rr, y0 - rr, x0 + rr, y0 + rr], fill=col + (255,))
        dr.ellipse([x0 - rr * 0.35, y0 - rr * 0.35, x0 + rr * 0.35, y0 + rr * 0.35], fill=(255, 220, 80, 255))
    gr = np.asarray(grass, np.float32) / 255
    S['grass'] = gr
    S['GY'] = GY - 120
    gyy, gxx = np.mgrid[0:gh, 0:W].astype(np.float32)
    S['g_yy'], S['g_xx'] = gyy, gxx
    S['g_w'] = np.clip(gyy / gh, 0.15, 1.0)

    # аспан-бұлт өтпелі бөлігі (табиғаттың үстінде)
    g = (YY / H)[..., None]
    c_top = np.array([0.03, 0.05, 0.16]); c_bot = top
    trans = c_top * (1 - g) + c_bot * g
    clouds = np.clip((noise2d(H, W, 90, 5) * 0.7 + noise2d(H, W, 30, 6) * 0.3 - 0.45) * 3.0, 0, 1)
    clouds *= np.clip(g[..., 0] * 1.6, 0, 1) * np.clip((1 - g[..., 0]) * 5, 0, 1)
    trans = trans * (1 - clouds[..., None] * 0.85) + np.array([1.0, 0.95, 0.9]) * clouds[..., None] * 0.85
    S['trans'] = trans

    # ғарыш (биіктігі 2H: жоғарғы жартысы — таза ғарыш, төменгісі — аспанға біртіндеп ауысады)
    H2 = 2 * H
    space = np.zeros((H2, W, 3), np.float32) + np.array([0.01, 0.012, 0.035])
    neb1 = np.clip(noise2d(H2, W, 160, 8) * 1.4 - 0.55, 0, 1) ** 1.5
    neb2 = np.clip(noise2d(H2, W, 120, 9) * 1.4 - 0.6, 0, 1) ** 1.5
    space += neb1[..., None] * np.array([0.45, 0.12, 0.55]) + neb2[..., None] * np.array([0.08, 0.30, 0.55])
    nstars = 2600
    nstars *= 2
    sx = rng.uniform(0, W, nstars); sy = rng.uniform(0, H2, nstars)
    sb = rng.random(nstars) ** 3
    star = np.zeros((H2, W), np.float32)
    np.add.at(star, (sy.astype(int), sx.astype(int)), 0.4 + 0.6 * sb)
    star = gaussian_filter(star, 0.8) * 4 + gaussian_filter(star, 3) * 6
    space += star[..., None] * np.array([1.0, 0.97, 0.92])
    # біртіндеп нашарлайтын жұлдыздар бөлігі (өтпелі бөлікпен жалғау)
    space = np.clip(space, 0, 1)
    yy2 = np.arange(H2, dtype=np.float32)[:, None, None]
    w = np.clip((yy2 - 0.75 * H) / (1.1 * H), 0, 1) ** 1.3
    upper = space * (1 - w) + np.concatenate([np.repeat(trans[:1], H, 0), trans], 0) * w
    S['upper'] = upper
    S['space'] = space[:H]
    S['sky_top'] = top
    S['bigstars'] = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(2, 5), rng.uniform(0, 6.28)) for _ in range(60)]

    # Жер (ғарыштан төмен қарағанда)
    R = 1500
    earth_tex = np.clip(noise2d(800, 2200, 70, 12) * 1.3 - 0.35, 0, 1)
    S['earth_tex'] = earth_tex
    S['earth_R'] = R

    # жылдам ағатын жұлдыздар (warp)
    nw = 320
    S['warp'] = (rng.uniform(-1, 1, nw), rng.uniform(-1, 1, nw), rng.uniform(0.05, 1, nw))
    return S

S = None

def init(last_path, person_path):
    global S
    S = build_static(last_path, person_path)

# ───────────────────── динамикалық бөлшектер ─────────────────────
PR = np.random.default_rng(11)
PETALS = [dict(x=PR.uniform(-100, W + 100), y=PR.uniform(-200, H), vx=PR.uniform(40, 120), vy=PR.uniform(30, 110),
               s=PR.uniform(7, 16), ph=PR.uniform(0, 6.28), kind=PR.integers(3)) for _ in range(70)]
POLLEN = [dict(x=PR.uniform(0, W), y=PR.uniform(300, H), ph=PR.uniform(0, 6.28), s=PR.uniform(2, 5)) for _ in range(90)]
BUTTER = [dict(cx=PR.uniform(150, 930), cy=PR.uniform(1150, 1650), ax=PR.uniform(120, 260), ay=PR.uniform(60, 160),
               f=PR.uniform(0.25, 0.5), ph=PR.uniform(0, 6.28), col=c) for c in [(255, 150, 40), (120, 180, 255), (255, 240, 120), (240, 120, 200)]]
BIRDS = [dict(x0=-80 - i * 70, y0=380 + (i % 3) * 45 + i * 12, v=170) for i in range(6)]
SPARKS = [dict(t0=PR.uniform(T_LIFT[0] - 0.4, T_SHRINK[1]), x=PR.normal(0, 140), v=PR.uniform(700, 1500), s=PR.uniform(2, 6)) for _ in range(260)]

def draw_nature_overlay(t):
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    glow = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov); dg = ImageDraw.Draw(glow)
    # құстар
    for b in BIRDS:
        x = b['x0'] + b['v'] * t; y = b['y0'] + 10 * math.sin(t * 2 + x * 0.01)
        f = math.sin(t * 9 + b['x0']) * 9
        d.line([(x - 16, y - f), (x, y), (x + 16, y - f)], fill=(50, 50, 70, 220), width=3)
    # көбелектер
    for bt in BUTTER:
        x = bt['cx'] + bt['ax'] * math.sin(bt['f'] * 6.28 * t + bt['ph'])
        y = bt['cy'] + bt['ay'] * math.sin(bt['f'] * 2 * 6.28 * t + bt['ph'] * 1.3)
        fl = abs(math.sin(t * 22 + bt['ph'])) * 0.8 + 0.2
        wv = 22 * fl
        c = bt['col'] + (240,)
        d.ellipse([x - wv, y - 20, x, y + 2], fill=c); d.ellipse([x, y - 20, x + wv, y + 2], fill=c)
        d.ellipse([x - wv * 0.7, y - 2, x, y + 14], fill=c); d.ellipse([x, y - 2, x + wv * 0.7, y + 14], fill=c)
        d.line([(x, y - 14), (x, y + 12)], fill=(40, 30, 30, 255), width=3)
    # жапырақтар мен гүл жапырақшалары
    for p in PETALS:
        x = (p['x'] + p['vx'] * t + 40 * math.sin(t * 1.3 + p['ph'])) % (W + 200) - 100
        y = (p['y'] + p['vy'] * t) % (H + 200) - 100
        s = p['s']; rot = math.sin(t * 2.5 + p['ph'])
        col = [(255, 170, 200, 235), (130, 200, 90, 235), (255, 220, 120, 235)][p['kind']]
        d.ellipse([x - s, y - s * abs(rot) * 0.6 - 2, x + s, y + s * abs(rot) * 0.6 + 2], fill=col)
    # тозаң (жарқыраған нүктелер)
    for q in POLLEN:
        x = q['x'] + 30 * math.sin(t * 0.7 + q['ph']); y = q['y'] - 25 * t + 20 * math.cos(t + q['ph'])
        a = int(150 + 100 * math.sin(t * 3 + q['ph']))
        s = q['s']
        dg.ellipse([x - s * 3, y - s * 3, x + s * 3, y + s * 3], fill=(255, 230, 150, a // 3))
        dg.ellipse([x - s, y - s, x + s, y + s], fill=(255, 250, 220, a))
    glow = glow.filter(ImageFilter.GaussianBlur(2))
    return Image.alpha_composite(ov, glow)

def over(base, rgba):
    a = rgba[..., 3:4]
    return base * (1 - a) + rgba[..., :3] * a

def nature_frame(t):
    img = S['land'].copy()
    # күн сәулелері
    th, dd = S['sun_th'], S['sun_d']
    rays = (0.5 + 0.5 * np.cos(14 * th + t * 0.35)) ** 6 * np.exp(-dd / 700) * np.clip((dd - 150) / 80, 0, 1)
    img += np.array([1.0, 0.9, 0.6]) * (rays * 0.35)[..., None]
    # шөп — желмен тербелу
    g = S['grass']
    sway = (10 * np.sin(1.6 * t + S['g_xx'] * 0.006 + S['g_yy'] * 0.004) + 4 * np.sin(3.1 * t + S['g_xx'] * 0.02)) * S['g_w']
    gw = np.stack([map_coordinates(g[..., c], [S['g_yy'], S['g_xx'] + sway], order=1, mode='nearest') for c in range(4)], -1)
    y0 = S['GY']
    img[y0:] = over(img[y0:], gw[:H - y0])
    ov = np.asarray(draw_nature_overlay(t), np.float32) / 255
    img = over(img, ov)
    # көтерілер алдында аспанның жоғарғы шетін бұлт бөлігінің түсіне жұмсақ жалғау
    bl = ease(prog(t, T_LIFT[0] - 0.5, T_LIFT[0] + 0.3))
    if bl > 0:
        k = (1 - np.clip(np.arange(500, dtype=np.float32) / 500, 0, 1) ** 0.8)[:, None, None] * bl
        img[:500] = img[:500] * (1 - k) + S['upper'][-1][None] * k
    return np.clip(img, 0, 1.2)

def space_frame(t, shift):
    sp = S['space']
    if shift:
        sp = np.roll(sp, int(shift), axis=0)
    sp = sp.copy()
    return sp

def earth_overlay(img, t, cy_top):
    """Жер шарының иінін төменде салу; cy_top — горизонттың y координатасы."""
    R = S['earth_R']
    cx, cy = W / 2, cy_top + R
    y0 = max(int(cy_top) - 650, 0)
    if y0 >= H:
        return img
    yy = YY[y0:]; xx = XX[y0:]
    d = np.hypot(xx - cx, yy - cy)
    inside = np.clip(R - d, 0, 2) / 2
    # бет бедері
    u = ((np.arctan2(yy - cy, xx - cx) + math.pi) / (2 * math.pi) * 6000 + t * 25).astype(int) % S['earth_tex'].shape[1]
    v = np.clip((R - d) / 3, 0, S['earth_tex'].shape[0] - 1).astype(int)
    land = S['earth_tex'][v, u]
    surf = np.array([0.05, 0.22, 0.55]) * (1 - land[..., None]) + np.array([0.15, 0.45, 0.18]) * land[..., None]
    light = np.clip(1 - (R - d) / 900, 0.35, 1)[..., None]
    surf = surf * light + np.array([0.4, 0.7, 1.0]) * np.exp(-(R - d) / 40)[..., None] * 0.6
    atm = np.exp(-np.abs(d - R) / 35) * 0.9 + np.exp(-np.maximum(d - R, 0) / 160) * 0.35
    out = img[y0:] * (1 - inside[..., None]) + surf * inside[..., None]
    out = out + np.array([0.35, 0.65, 1.0]) * atm[..., None] * (1 - inside[..., None] * 0.6)
    img[y0:] = out
    return img

def draw_warp(img, t, strength, speed):
    if strength <= 0:
        return img
    ov = Image.new('L', (W, H), 0)
    d = ImageDraw.Draw(ov)
    wx, wy, wz = S['warp']
    cx, cy = W / 2, 700
    for i in range(len(wx)):
        z = (wz[i] - t * 0.45 * speed) % 1.0 + 0.02
        z2 = z + 0.02 + 0.10 * speed
        x1, y1 = cx + wx[i] / z * 260, cy + wy[i] / z * 260
        x2, y2 = cx + wx[i] / z2 * 260, cy + wy[i] / z2 * 260
        b = int(255 * min(1, (1 - z) * 1.2) * strength)
        d.line([(x2, y2), (x1, y1)], fill=b, width=2 if z > 0.3 else 3)
    a = np.asarray(ov, np.float32)[..., None] / 255
    return img + a * np.array([0.85, 0.92, 1.0])

def draw_sparks(img, t, amount, px, py):
    if amount <= 0:
        return img
    ov = Image.new('L', (W, H), 0)
    d = ImageDraw.Draw(ov)
    for s in SPARKS:
        dt = t - s['t0']
        if dt < 0 or dt > 1.4:
            continue
        x = px + s['x'] * (1 + dt); y = py + s['v'] * dt
        L = 25 + s['v'] * 0.03
        b = int(255 * (1 - dt / 1.4) * amount)
        d.line([(x, y), (x, y + L)], fill=b, width=int(s['s']))
    a = np.asarray(ov.filter(ImageFilter.GaussianBlur(1.5)), np.float32)[..., None] / 255
    return img + a * np.array([1.0, 0.85, 0.5]) * 1.3

def place_person(img, t, scale, dy, glow_amt, mist_amt=0.0, cx=W / 2, cy=None):
    rgb, a, gl, ms = S['p_rgb'], S['p_a'], S['p_glow'], S['p_mist']
    # дем алу сияқты жеңіл тербеліс
    breathe = 1 + 0.006 * math.sin(t * 2.2)
    sc = scale * breathe
    if abs(sc - 1) > 1e-3 or dy:
        ax, ay = W / 2, HEAD[1]
        tx, ty = cx, (cy if cy is not None else HEAD[1] + dy)
        sxm = (XX - tx) / sc + ax
        sym = (YY - ty) / sc + ay
        rgb = np.stack([map_coordinates(rgb[..., c], [sym, sxm], order=1, cval=0) for c in range(3)], -1)
        a = map_coordinates(a, [sym, sxm], order=1, cval=0)
        gl = map_coordinates(gl, [sym, sxm], order=1, cval=0)
        ms = map_coordinates(ms, [sym, sxm], order=1, cval=0)
    img = img + np.array([1.0, 0.82, 0.45]) * (gl * glow_amt)[..., None]
    img = img * (1 - a[..., None]) + rgb * a[..., None]
    if mist_amt > 0:   # денесінің төменгі жағын жасыратын жылы жарық бұлты
        m = ms * mist_amt
        img = img * (1 - 0.75 * m[..., None]) + np.array([1.0, 0.88, 0.62]) * m[..., None] * 0.85
    # жеңіл алтын шет жарығы
    return img

def flare(img, t, x, y, amt):
    if amt <= 0:
        return img
    d = np.hypot(XX - x, YY - y)
    core = np.exp(-(d / 18) ** 2) * 2 + np.exp(-d / 120) * 0.6
    cross = (np.exp(-np.abs(YY - y) / 3) * np.exp(-np.abs(XX - x) / 420) +
             np.exp(-np.abs(XX - x) / 3) * np.exp(-np.abs(YY - y) / 420)) * 0.9
    return img + np.array([1.0, 0.92, 0.75]) * ((core + cross) * amt)[..., None]

# ───────────────────── бір кадр ─────────────────────
def render(i):
    t = i / FPS
    rv = ease(prog(t, *T_REVEAL))
    lift = ease_io(prog(t, *T_LIFT))
    shrink = prog(t, *T_SHRINK)

    if t < T_LIFT[0]:
        bg = nature_frame(t)
        if rv < 1:
            d = S['sun_d']
            R = rv * 2300
            m = np.clip((R - d) / 260, 0, 1)
            ring = np.exp(-((d - R) / 90) ** 2) * (1 - rv) * 0.9
            bg = S['orig'] * (1 - m[..., None]) + bg * m[..., None] + ring[..., None] * np.array([1, 0.95, 0.8])
        person_amt = 1.0
    elif t < T_LIFT[1] + 0.01:
        # дүние: [ғарыш | өтпелі | табиғат], камера жоғары қозғалады
        s = lift * 2 * H
        nat = nature_frame(t)
        world_needed = []
        bg = np.zeros((H, W, 3), np.float32)
        # әр бөліктің экрандағы y-ығысуы
        for sec, off in ((S['upper'], -2 * H), (nat, 0)):
            y0 = int(round(off + s))
            a0, a1 = max(y0, 0), min(y0 + H, H)
            a1 = min(y0 + sec.shape[0], H)
            if a1 > a0:
                bg[a0:a1] = sec[a0 - y0:a1 - y0]
        # жоғарғы жұлдыздарды өтпелі бөлікке біртіндеп қосу
        bg = np.clip(bg, 0, 1.3)
        sp = math.sin(math.pi * prog(t, *T_LIFT))  # жылдамдық
        # жылдамдық сызықтары
        ov = Image.new('L', (W, H), 0); dd = ImageDraw.Draw(ov)
        for k in range(26):
            x = (k * 157.3 + 40 * math.sin(k)) % W
            y = (k * 331.7 + t * 3600) % (H + 800) - 400
            dd.line([(x, y), (x, y + 420 * sp)], fill=int(70 * sp), width=1)
        bg = bg + (np.asarray(ov.filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255)[..., None] * np.array([0.9, 0.95, 1])
        le = prog(lift, 0.72, 1.0)
        if le > 0:
            bg = earth_overlay(bg, t, H + 260 - 780 * ease_io(le))
        person_amt = 1.0
    else:
        bg = space_frame(t, 0)
        tt = prog(t, T_LIFT[1], DUR)
        bg = earth_overlay(bg, t, H - 520 + 380 * tt)
        bg = draw_warp(bg, t, ease(prog(t, T_LIFT[1] - 0.1, T_LIFT[1] + 0.5)) * (1 - 0.6 * prog(t, 6.9, 7.4)),
                       1 + 2 * ease(prog(t, 5.9, 6.9)))

    # жыпылықтаған үлкен жұлдыздар (ғарыш бөлігінде)
    # адам
    glow = 0.25 * rv + 0.6 * lift + 0.6 * ease(shrink)
    dy = -110 * lift + 8 * math.sin(t * 1.8) * (rv)
    sc = 1 - 0.12 * lift
    if t >= T_SHRINK[0]:
        e = ease_io(shrink)
        sc = (1 - 0.12) * (1 - e) + 0.001 * e
        cy = HEAD[1] - 110 + (700 - (HEAD[1] - 110)) * e
    else:
        cy = None
    if sc > 0.01:
        px_bottom = HEAD[1] + dy + (S['p_bottom'] - HEAD[1]) * sc
        bg = draw_sparks(bg, t, ease(prog(t, T_LIFT[0] - 0.3, T_LIFT[0] + 0.3)) * (1 - shrink), W / 2, px_bottom)
        bg = place_person(bg, t, sc, dy, glow * (1 if sc > 0.2 else sc / 0.2 + 0.5),
                          mist_amt=ease(prog(t, T_LIFT[0] - 0.4, T_LIFT[0] + 0.3)) * (1 - 0.15 * math.sin(t * 5) ** 2), cy=cy)
    # жұлдызға айналу
    fl = 0.0
    if t >= T_SHRINK[0]:
        fl = ease(prog(t, 6.55, 6.95)) * 1.4 - 0.9 * ease(prog(t, 6.95, 7.35))
        fl = max(fl, 0) + 0.25 * ease(prog(t, 6.8, 7.0)) * (1 + 0.3 * math.sin(t * 18))
    bg = flare(bg, t, W / 2, 700, fl)
    # ақ жарқыл ауысуы (табиғат→ғарыш шекарасы емес, көрініс басы)
    flash = math.exp(-((t - 0.35) / 0.25) ** 2) * 0.35
    bg = bg + flash
    # соңында қараю
    bg = bg * (1 - ease(prog(t, *T_FADE)))
    # жеңіл виньетка
    v = 1 - 0.25 * (((XX - W / 2) / W) ** 2 + ((YY - H / 2) / H) ** 2) * 2
    bg = bg * v[..., None]
    return (np.clip(bg, 0, 1) * 255).astype(np.uint8).tobytes()

if __name__ == '__main__':
    last, person = sys.argv[1], sys.argv[2]
    only = sys.argv[3] if len(sys.argv) > 3 else None
    init(last, person)
    if only:   # тест кадрлары: "2.0,4.5,6.8" → PNG
        for tt in only.split(','):
            fr = np.frombuffer(render(int(float(tt) * FPS)), np.uint8).reshape(H, W, 3)
            Image.fromarray(fr).save(f'test_{tt}.png')
        sys.exit()
    out = sys.stdout.buffer
    with Pool(4) as pool:
        for b in pool.imap(render, range(N), chunksize=2):
            out.write(b)

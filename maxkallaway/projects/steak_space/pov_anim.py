# Бірінші жақтан (POV) нұсқа: түпнұсқа кадр (9,0 с) → камера бетке жақындап, ол көзін жұмады →
# «көзін ашқанда» оның көзімен: күн батқан теңіз үстімен ұшу → жоғары қарап бұлттың ішінен өту →
# бұлттың үстінен ғарышқа → ХҒС терезесінен Жер көкжиегінен шыққан күн (ESA/NASA).
# Қолданылуы: python3 pov_anim.py <workdir> [тест уақыттары "1.0,2.5"]
# workdir: last.png, sea.npy, clouds.npy, earth.npy (uint8 [N,1920,1080,3], 60 fps)
import sys, math
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, zoom as ndzoom
from multiprocessing import Pool

W, H, FPS = 1080, 1920, 60
DUR = 8.8
N = int(round(DUR * FPS))

T_PUSH = (0.0, 0.8)       # бетке жақындау
T_CLOSE = (0.58, 0.8)      # көз жұмылады (қараңғы)
T_OPEN = (0.8, 1.1)       # көз ашылады — POV (су астында)
T_BREACH = (1.12, 1.4)    # су бетін жарып шығу: су сызығы кадрдан төмен өтеді
T_DROPS = (1.3, 2.5)      # линзадағы тамшылар ағып кетеді
SEA_START, SEA_SPEED = 1.1, 1.6
T_TILT = (3.7, 5.2)       # жоғары қарау: теңіз төмен кетеді, бұлт түседі
CLOUD_START = 4.0
T_DARK = (5.35, 6.05)     # бұлттың үстіндегі аспан қараяды
EARTH_START, EARTH_SPEED = 5.85, 1.6
T_EARTH = (5.8, 6.2)
T_FADE = (8.35, 8.8)
FACE = (540.0, 520.0)

def clamp(x, a=0.0, b=1.0): return min(max(x, a), b)
def prog(t, a, b): return clamp((t - a) / (b - a))
def ss(x): x = clamp(x); return x * x * (3 - 2 * x)
def sio(x): x = clamp(x); return 0.5 - 0.5 * math.cos(math.pi * x)

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
D = {}

def blur(img, s, f=4):
    if s <= 0.3: return img
    small = img[::f, ::f]
    b = gaussian_filter(small, (s / f, s / f, 0) if img.ndim == 3 else s / f)
    z = (H / b.shape[0], W / b.shape[1], 1) if img.ndim == 3 else (H / b.shape[0], W / b.shape[1])
    return ndzoom(b, z, order=1)[:H, :W]

def init(wd):
    D['orig'] = np.asarray(Image.open(f'{wd}/last.png').convert('RGB'), np.float32) / 255
    for k in ('sea', 'clouds', 'earth'):
        D[k] = np.load(f'{wd}/{k}.npy', mmap_mode='r')

def clip(name, t, start, speed=1.0):
    arr = D[name]
    i = int(round((t - start) * speed * FPS))
    return np.asarray(arr[min(max(i, 0), len(arr) - 1)], np.float32) / 255

def xform(img, sc=1.0, ang=0.0, cx=W / 2, cy=H / 2, tx=0.0, ty=0.0, src=None):
    """Кадрды (cx,cy) айналасында sc есе үлкейтіп, ang радианға бұрып, (tx,ty)-ге жылжыту."""
    if abs(sc - 1) < 1e-4 and abs(ang) < 1e-5 and not tx and not ty:
        return img
    sx0, sy0 = src if src else (cx, cy)
    dx, dy = XX - cx - tx, YY - cy - ty
    c, s = math.cos(ang), math.sin(ang)
    rx, ry = c * dx + s * dy, -s * dx + c * dy
    sx, sy = rx / sc + sx0, ry / sc + sy0
    return np.stack([map_coordinates(img[..., k], [sy, sx], order=1, mode='reflect') for k in range(3)], -1)

def sunset_grade(img, keep=0.25):
    """Алтын түсті күн батуы: көлеңке — терең көк-күлгін, орта — мыс, жарық — алтын."""
    l = img.mean(-1, keepdims=True)
    lo = np.array([0.03, 0.07, 0.15]); mid = np.array([0.86, 0.46, 0.24]); hi = np.array([1.0, 0.88, 0.62])
    l = np.clip((l - 0.08) * 1.25, 0, 1)
    g = np.where(l < 0.5, lo + (mid - lo) * (l / 0.5) ** 1.4, mid + (hi - mid) * np.clip((l - 0.5) / 0.5, 0, 1))
    return img * keep + g * (1 - keep)

BR = np.random.default_rng(21)
BUBBLES = [(BR.uniform(0, W), BR.uniform(400, H + 300), BR.uniform(5, 26), BR.uniform(500, 1100), BR.uniform(0, 6.3)) for _ in range(70)]
DROPS = [(BR.uniform(0, W), BR.uniform(-100, H), BR.uniform(14, 70), BR.uniform(60, 520), BR.uniform(0.7, 1.0)) for _ in range(26)]

def underwater(t, sea):
    """Су астынан жоғары қарау: жарық су беті, сәулелер, толқынды бұрмалау, көпіршіктер."""
    ph = t * 3.0
    dx = 14 * np.sin(YY * 0.012 + ph) + 8 * np.sin(XX * 0.02 - ph * 1.3)
    dy = 10 * np.sin(XX * 0.015 + ph * 0.8)
    surf = np.stack([map_coordinates(sea[..., k], [np.clip(YY * 0.45 + dy, 0, H - 1), XX + dx], order=1, mode='reflect') for k in range(3)], -1)
    surf = blur(surf, 14)
    g = np.clip(1 - YY / 1500, 0, 1)[..., None]
    deep = np.array([0.02, 0.10, 0.13]) * (1 - g) + np.array([0.20, 0.42, 0.45]) * g
    img = deep + surf * np.array([0.55, 0.8, 0.8]) * g ** 1.5
    rays = (0.5 + 0.5 * np.sin(XX * 0.018 + YY * 0.004 + np.sin(ph) * 1.5)) ** 8 * g[..., 0] ** 2
    img = img + rays[..., None] * np.array([0.25, 0.35, 0.3])
    caus = (0.5 + 0.5 * np.sin(XX * 0.05 + 2 * np.sin(YY * 0.03 + ph)) * np.sin(YY * 0.045 + ph * 1.4)) ** 6
    img = img + caus[..., None] * 0.08 * g
    # көпіршіктер
    for (x0, y0, r, v, p0) in BUBBLES:
        y = y0 - v * (t - 0.8); x = x0 + 12 * math.sin(t * 6 + p0)
        if y < -40 or y > H + 40: continue
        y0i, y1i = int(max(y - r - 2, 0)), int(min(y + r + 2, H)); x0i, x1i = int(max(x - r - 2, 0)), int(min(x + r + 2, W))
        if y1i <= y0i or x1i <= x0i: continue
        d = np.hypot(XX[y0i:y1i, x0i:x1i] - x, YY[y0i:y1i, x0i:x1i] - y) / r
        ring = np.exp(-((d - 0.92) / 0.09) ** 2) * 0.55 + np.exp(-(np.hypot(XX[y0i:y1i, x0i:x1i] - x + r * 0.35, YY[y0i:y1i, x0i:x1i] - y + r * 0.35) / (r * 0.18)) ** 2) * 0.9
        img[y0i:y1i, x0i:x1i] += ring[..., None] * np.array([0.8, 0.95, 1.0])
    return img

def drops(img, t):
    """Линзадағы су тамшылары: ішінде кескін аударылып сынады, төмен ағып, кебеді."""
    k = prog(t, *T_DROPS)
    if k >= 1 or t < T_DROPS[0]: return img
    dxm = np.zeros((H, W), np.float32); dym = np.zeros((H, W), np.float32); hl = np.zeros((H, W), np.float32); rimm = np.zeros((H, W), np.float32)
    life = 1 - ss(k)
    for (x0, y0, r0, v, keep) in DROPS:
        r = r0 * (0.4 + 0.6 * life) * keep
        if r < 4: continue
        x = x0; y = y0 + v * max(t - T_DROPS[0], 0) ** 1.6
        y0i, y1i = int(max(y - r * 1.3, 0)), int(min(y + r * 1.3, H)); x0i, x1i = int(max(x - r, 0)), int(min(x + r, W))
        if y1i <= y0i or x1i <= x0i: continue
        ex = (XX[y0i:y1i, x0i:x1i] - x) / r; ey = (YY[y0i:y1i, x0i:x1i] - y) / (r * 1.25)
        d2 = ex ** 2 + ey ** 2
        m = d2 < 1
        dxm[y0i:y1i, x0i:x1i] = np.where(m, -ex * r * 1.6, dxm[y0i:y1i, x0i:x1i])
        dym[y0i:y1i, x0i:x1i] = np.where(m, -ey * r * 1.9, dym[y0i:y1i, x0i:x1i])
        rimm[y0i:y1i, x0i:x1i] = np.maximum(rimm[y0i:y1i, x0i:x1i], np.where(m, np.clip((d2 - 0.75) / 0.25, 0, 1), 0))
        hl[y0i:y1i, x0i:x1i] += np.exp(-(((ex + 0.35) ** 2 + (ey + 0.45) ** 2) / 0.02)) * m
    if not dxm.any(): return img
    ref = np.stack([map_coordinates(img[..., c], [YY + dym, XX + dxm], order=1, mode='reflect') for c in range(3)], -1)
    inside = (dxm != 0) | (dym != 0)
    out = np.where(inside[..., None], ref * (1 - 0.18 * rimm[..., None]) + 0.02, img)
    return out + hl[..., None] * 0.45 * life

def pov_scene(t):
    """Көздің алдындағы көрініс (теңіз → бұлт → ғарыш)."""
    sea = sunset_grade(clip('sea', t, SEA_START, SEA_SPEED), keep=0.35)
    tl = sio(prog(t, *T_TILT))
    view = sea
    if tl > 0:
        cl = sunset_grade(clip('clouds', t, CLOUD_START))
        band = 600
        stack = np.concatenate([cl, sea], 0)
        idx = np.arange(2 * H)[:, None, None]
        mid = cl[-1:] * 0.5 + sea[:1] * 0.5
        k = np.clip((idx - (H - band / 2)) / band, 0, 1)
        stack = np.where(idx < H, stack * (1 - np.clip(k * 2, 0, 1)) + mid * np.clip(k * 2, 0, 1),
                         stack * np.clip((k - 0.5) * 2, 0, 1) + mid * (1 - np.clip((k - 0.5) * 2, 0, 1)))
        y0 = int(round(H - tl * H))
        v = math.sin(math.pi * prog(t, *T_TILT)) * 110
        if v > 4:
            acc = np.zeros((H, W, 3), np.float32); ks = 7
            for j in range(ks):
                yy = min(max(int(round(y0 + (j - ks // 2) * v / ks)), 0), H)
                acc += stack[yy:yy + H]
            view = acc / ks
        else:
            view = stack[y0:y0 + H]
    dk = ss(prog(t, *T_DARK))
    if dk > 0:
        g = np.clip(1 - YY / 1700, 0, 1)[..., None]
        d = np.clip(dk * 1.7 - (1 - g) * 0.7, 0, 1)
        view = view * (1 - d) + view * np.array([0.04, 0.04, 0.1]) * d
    # ұшудың сезімі: алға жылжу (баяу үлкею), жеңіл бүйірге еңкею, тербеліс
    fly = prog(t, T_OPEN[0], T_TILT[1])
    sc = 1.04 + 0.10 * fly
    # үлгіден өзгеше: бүйірге баяу еңкею (банк) + жеңіл тербеліс
    bank = 5.0 * math.sin(math.pi * prog(t, 1.4, 3.9))
    ang = math.radians(bank + 1.5 * math.sin(t * 1.3)) * (1 - prog(t, 5.0, 6.0))
    ty = 7 * math.sin(t * 3.1) * (1 - prog(t, 5.0, 6.0))
    view = xform(view, sc, ang, ty=ty)
    e = ss(prog(t, *T_EARTH))
    if e > 0:
        ea = clip('earth', t, EARTH_START, EARTH_SPEED)
        ea = xform(ea, 1.0 + 0.06 * prog(t, EARTH_START, DUR), math.radians(-1.5) * prog(t, EARTH_START, DUR))
        view = view * (1 - e) + ea * e
    return view

def lids(t):
    """Қабақ маскасы: 0 — жабық, 1 — толық ашық."""
    o = sio(prog(t, *T_OPEN))
    if o >= 1: return None
    ry = 60 + o * 1700; rx = 650 + o * 1000
    d = ((XX - W / 2) / rx) ** 2 + ((YY - H * 0.47) / ry) ** 2
    return np.clip((1 - d) / 0.35, 0, 1)

def render(i):
    t = i / FPS
    if t < T_OPEN[0]:
        p = sio(prog(t, *T_PUSH))
        img = xform(D['orig'], 1 + 1.1 * p, cx=W / 2, cy=H / 2, src=(FACE[0], FACE[1] + (H / 2 - FACE[1]) * (1 - p)))
        c = ss(prog(t, *T_CLOSE))
        img = img * (1 - c)
        grain_k = 0.4
    else:
        view = pov_scene(t)
        br = prog(t, *T_BREACH)
        if br < 1:   # су астында → су бетін жарып шығу
            uw = underwater(t, clip('sea', SEA_START, SEA_START, SEA_SPEED))
            line = -150 + (H + 300) * sio(br)               # су сызығы жоғарыдан төмен өтеді
            if br <= 0:
                view = uw
            else:
                wob = 25 * np.sin(XX * 0.01 + t * 9)
                above = (YY < line + wob)
                men = np.exp(-((YY - line - wob) / 18) ** 2)
                view = np.where(above[..., None], view, uw) + men[..., None] * np.array([0.9, 0.95, 1.0]) * 0.8
        o = prog(t, *T_OPEN)
        if o < 1:   # көз енді ашылды: бұлыңғыр, қабақпен
            view = blur(view, 20 * (1 - ss(o)) ** 1.5, f=4)
            view = view * lids(t)[..., None]
        view = drops(view, t)
        fl = math.exp(-((t - 1.3) / 0.09) ** 2) * 0.45     # судан шыққандағы жарқыл
        img = view + fl
        grain_k = 1.0
    # ауысудағы жарқыл (бұлтқа кіру/шығу), бұлт тұманы
    fog = math.exp(-((t - 4.4) / 0.32) ** 2) * 0.6
    if fog > 0.01:
        f = sunset_grade(clip('clouds', t + 0.3, CLOUD_START))
        img = img * (1 - fog) + blur(f, 25) * fog * 1.05
    img = img * (1 - ss(prog(t, *T_FADE)))
    v = 1 - 0.28 * (((XX - W / 2) / W) ** 2 * 2 + ((YY - H / 2) / H) ** 2 * 2)
    img = img * v[..., None]
    rg = np.random.default_rng(i)
    img = img + rg.normal(0, 0.013, (H // 2, W // 2, 1)).astype(np.float32).repeat(2, 0).repeat(2, 1) * grain_k
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()

if __name__ == '__main__':
    wd = sys.argv[1]
    if len(sys.argv) > 2:
        init(wd)
        for tt in sys.argv[2].split(','):
            fr = np.frombuffer(render(int(round(float(tt) * FPS))), np.uint8).reshape(H, W, 3)
            Image.fromarray(fr).save(f'{wd}/test_{tt}.png')
        sys.exit()
    out = sys.stdout.buffer
    with Pool(4, initializer=init, initargs=(wd,)) as pool:
        for b in pool.imap(render, range(N), chunksize=2):
            out.write(b)

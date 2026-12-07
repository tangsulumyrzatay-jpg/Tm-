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
T_OPEN = (0.8, 1.45)      # көз ашылады — POV
SEA_START, SEA_SPEED = 0.8, 1.6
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

def sunset_grade(img):
    """Күндізгі бұлтты күн батқан теңіздің палитрасына келтіру (күлгін-қызғылт)."""
    l = img.mean(-1, keepdims=True)
    lo = np.array([0.16, 0.13, 0.30]); mid = np.array([0.62, 0.42, 0.60]); hi = np.array([1.0, 0.80, 0.74])
    g = np.where(l < 0.5, lo + (mid - lo) * (l / 0.5), mid + (hi - mid) * ((l - 0.5) / 0.5))
    return img * 0.25 + g * 0.75

def pov_scene(t):
    """Көздің алдындағы көрініс (теңіз → бұлт → ғарыш)."""
    sea = clip('sea', t, SEA_START, SEA_SPEED)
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
    sc = 1.02 + 0.10 * fly
    ang = math.radians(2.2 * math.sin(t * 1.3) * (1 - prog(t, 5.0, 6.0)))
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
    ry = 40 + o * 1500; rx = 600 + o * 900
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
        o = prog(t, *T_OPEN)
        if o < 1:   # көз енді ашылды: бұлыңғыр, жарықты, қабақпен
            view = blur(view, 22 * (1 - ss(o)) ** 1.5, f=4)
            view = view * (1 + 0.35 * (1 - ss(o)))
            m = lids(t)
            view = view * m[..., None]
        img = view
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

# Реалистік нұсқа: түпнұсқа кадр (9,0 с) → нақты табиғат түсірілімі → камера жоғары көтеріліп,
# нақты бұлттың ішінен шығады → ХҒС-тан түсірілген нақты Жер (ESA/NASA).
# Қолданылуы:
#   python3 real_anim.py <workdir> [тест уақыттары: "1.0,2.5"]
# workdir ішінде: last.png, person.png, nature.npy, clouds.npy, earth.npy (uint8 [N,1920,1080,3], 60 fps)
# Кадрларды stdout-қа rawvideo (rgb24, 1080x1920, 60fps) ретінде жазады.
import sys, os, math
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, binary_erosion, distance_transform_edt, zoom as ndzoom
from multiprocessing import Pool

W, H, FPS = 1080, 1920, 60
DUR = 8.0
N = int(DUR * FPS)

# ── тайминг ──
T_PUSH = (0.0, 1.8)        # камера баяу жақындайды (1.0 → 1.25)
T_TONAT = (0.85, 1.75)     # мейрамхана → табиғат (жарықпен ауысу)
T_TILT = (3.7, 5.3)        # камера жоғары: табиғат төмен кетеді, бұлт шығады
NAT_START = 0.85           # табиғат клипі осы сәттен ойнайды
CLOUD_START = 4.0          # бұлт клипі осы сәттен ойнайды
T_TOSPACE = (5.55, 6.35)   # бұлт үстіндегі аспан → ғарыш
EARTH_START = 5.75
T_FADE = (7.55, 8.0)

HEAD0 = (540.0, 510.0)     # бастың түпнұсқа кадрдағы орны
SC1, HEAD1 = 1.25, (540.0, 640.0)

def clamp(x, a=0.0, b=1.0): return min(max(x, a), b)
def prog(t, a, b): return clamp((t - a) / (b - a))
def ss(x): x = clamp(x); return x * x * (3 - 2 * x)
def sio(x): x = clamp(x); return 0.5 - 0.5 * math.cos(math.pi * x)

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
D = {}

def blur(img, s, f=4):
    small = img[::f, ::f]
    sig = (s / f, s / f, 0) if img.ndim == 3 else s / f
    b = gaussian_filter(small, sig)
    z = (H / b.shape[0], W / b.shape[1], 1) if img.ndim == 3 else (H / b.shape[0], W / b.shape[1])
    return ndzoom(b, z, order=1)[:H, :W]

def init(wd):
    D['orig'] = np.asarray(Image.open(f'{wd}/last.png').convert('RGB'), np.float32) / 255
    p = np.asarray(Image.open(f'{wd}/person.png').convert('RGBA'), np.float32) / 255
    rgb, a = p[..., :3].copy(), p[..., 3].copy()
    # шаштың сыртқы шетіндегі фон қалдықтары (шырша ойыншығы, шамдар, жапырақ) — алып тастау.
    # Шаш қара әрі түссіз, сондықтан шаш шетіндегі ашық не түрлі-түсті пикселдер — фон.
    inner = binary_erosion(a > 0.5, iterations=10)
    dist = distance_transform_edt(~inner)
    mx, mn = rgb.max(-1), rgb.min(-1)
    bad = (dist > 0) & (dist < 25) & (YY < 420) & (((mx - mn) > 0.12) | (mx > 0.42))
    bad = gaussian_filter(bad.astype(np.float32), 2.5) > 0.12
    bad &= (dist > 0) & (YY < 420)
    rgb[bad] = np.array([0.075, 0.065, 0.065]); a[bad] *= 0.5
    # шаштың оң жағындағы шырша ойыншығы мен шамдар (нақты аймақ)
    reg = (((YY > 410) & (YY < 495) & (XX > 640) & (XX < 720)) |
           ((YY > 345) & (YY < 400) & (XX > 540) & (XX < 610)) |
           ((YY > 335) & (YY < 365) & (XX > 480) & (XX < 520)))
    r_, g_, b_ = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    junk = reg & ((b_ > r_ + 0.05) | ((r_ - g_ > 0.3) & (r_ > 0.5)) | ((mx > 0.6) & (mx - mn < 0.15)))
    junk = gaussian_filter(junk.astype(np.float32), 2.0) > 0.1
    junk &= reg
    # ойыншық тұрған жерге бастың сол жағындағы шашты айналы көшіру
    box = (YY > 400) & (YY < 505) & (XX > 630) & (XX < 730)
    mk = gaussian_filter((junk & box).astype(np.float32), 6)
    mk = np.clip(mk * 6, 0, 1) * box
    xm = np.clip(2 * 522 - XX, 0, W - 1).astype(int)
    yi = YY.astype(int)
    rgb = rgb * (1 - mk[..., None]) + rgb[yi, xm] * mk[..., None]
    a = a * (1 - mk) + a[yi, xm] * mk
    other = junk & ~box
    rgb[other] = np.array([0.075, 0.065, 0.065]); a[other] *= 0.6
    mx, mn = rgb.max(-1), rgb.min(-1)
    hair = np.array([0.075, 0.065, 0.065])
    # шеттің түсін тазалау: жартылай мөлдір пикселдерге іштегі түсті тарату (фонның ақшыл жиегі кетеді)
    core = a > 0.6
    _, (iy, ix) = distance_transform_edt(~core, return_indices=True)
    near = rgb[iy, ix]
    dark = (near.mean(-1) < 0.3)          # тек шаш пен көйлек шетін тазалаймыз (құлақ/тері өзгермейді)
    rgb = np.where(((a < 0.6) & dark)[..., None], near, rgb)
    a = np.where(dark, np.clip((a - 0.4) / 0.5, 0, 1), np.clip((a - 0.22) / 0.6, 0, 1))
    a = gaussian_filter(a, 0.8)
    D['p_rgb'], D['p_a'] = rgb, a
    for k in ('nature', 'clouds', 'earth'):
        D[k] = np.load(f'{wd}/{k}.npy', mmap_mode='r')
    # ғарыш үшін жұлдыздар (жоғарғы бөлікке, Жер видеосының қара аспанына қосылады)
    r = np.random.default_rng(5)
    n = 900
    st = np.zeros((H, W), np.float32)
    ys, xs = r.uniform(0, H, n).astype(int), r.uniform(0, W, n).astype(int)
    np.add.at(st, (ys, xs), r.random(n) ** 4 * 1.6 + 0.08)
    D['stars'] = np.clip(gaussian_filter(st, 0.7) * 3.2, 0, 1)

def frame_of(clip, t, start):
    arr = D[clip]
    i = int(round((t - start) * FPS))
    i = min(max(i, 0), len(arr) - 1)
    return np.asarray(arr[i], np.float32) / 255

def warp(img, sc, cx0, cy0, cx1, cy1, order=1, cval=0.0, ang=0.0):
    """(cx0,cy0) нүктесін (cx1,cy1)-ге көшіріп, sc есе үлкейту және ang радианға бұру."""
    dx, dy = XX - cx1, YY - cy1
    if ang:
        c, s_ = math.cos(ang), math.sin(ang)
        dx, dy = c * dx + s_ * dy, -s_ * dx + c * dy
    sx = dx / sc + cx0
    sy = dy / sc + cy0
    if img.ndim == 2:
        return map_coordinates(img, [sy, sx], order=order, mode='nearest' if cval is None else 'constant', cval=cval or 0)
    return np.stack([map_coordinates(img[..., c], [sy, sx], order=order, mode='nearest') for c in range(img.shape[2])], -1)

def shift_v(img, dy):
    """Кадрды тігінен жылжыту (бос жер жиекпен толады)."""
    dy = int(round(dy))
    if dy == 0: return img
    out = np.empty_like(img)
    if dy > 0:
        out[dy:] = img[:-dy]; out[:dy] = img[:1]
    else:
        out[:dy] = img[-dy:]; out[dy:] = img[-1:]
    return out

def grade(img, mul, lift=0.0, sat=1.0, gamma=1.0):
    g = np.clip(img, 0, None) ** gamma
    lum = g.mean(-1, keepdims=True)
    g = lum + (g - lum) * sat
    return g * np.array(mul, np.float32) + lift

# ───────────── фон ─────────────
def background(t):
    push = sio(prog(t, *T_PUSH))
    sc = 1 + (SC1 - 1) * push
    hx = HEAD0[0]; hy = HEAD0[1] + (HEAD1[1] - HEAD0[1]) * push
    tn = ss(prog(t, *T_TONAT))
    bg = None
    if tn < 1:
        bg = warp(D['orig'], sc, HEAD0[0], HEAD0[1], hx, hy)
        if tn > 0:
            bg = bg + (np.exp(-((XX - hx) ** 2 + (YY - hy + 60) ** 2) / (2 * 420 ** 2)) * tn * 0.9)[..., None] * np.array([1.0, 0.85, 0.6])
    if tn > 0 and t < T_TOSPACE[1]:
        nat = frame_of('nature', t, NAT_START)
        nat = blur(nat, 5.0 * (1 - 0.3 * tn), f=2) * 0.6 + nat * 0.4   # тереңдік (фон фокустан тыс)
        tl = sio(prog(t, *T_TILT))
        if tl > 0:
            cl = frame_of('clouds', t, CLOUD_START)
            off = tl * H
            # камера жоғары қарайды: табиғат төмен кетеді, бұлт жоғарыдан түседі
            band = 520
            stack = np.concatenate([cl, nat], 0)              # [бұлт; табиғат]
            yb = H                                            # жалғау шекарасы
            k = np.clip((np.arange(2 * H) - (yb - band / 2)) / band, 0, 1)[:, None, None]
            mid = (cl[-1:] * 0.5 + nat[:1] * 0.5)
            stack = np.where(np.arange(2 * H)[:, None, None] < yb,
                             stack * (1 - np.clip(k * 2, 0, 1)) + mid * np.clip(k * 2, 0, 1),
                             stack * np.clip((k - 0.5) * 2, 0, 1) + mid * (1 - np.clip((k - 0.5) * 2, 0, 1)))
            y0 = int(round(H - off))
            view = stack[y0:y0 + H]
            # тігінен қозғалыс бұлыңғырлығы (жылдамдыққа сай)
            v = math.sin(math.pi * prog(t, *T_TILT)) * 90
            if v > 4:
                acc = np.zeros_like(view)
                ks = 7
                for j in range(ks):
                    yy = int(round(y0 + (j - ks // 2) * v / ks))
                    yy = min(max(yy, 0), H)
                    acc += stack[yy:yy + H]
                view = acc / ks
            natv = view
        else:
            natv = nat
        # бұлт үстіндегі аспан → ғарыш
        sp = ss(prog(t, *T_TOSPACE))
        if sp > 0:
            g = np.clip(1 - YY / 1500, 0, 1)[..., None]     # жоғары жағы бірінші қараяды
            dark = np.clip(sp * 1.6 - (1 - g) * 0.6, 0, 1)
            natv = natv * (1 - dark) + natv * np.array([0.05, 0.08, 0.2]) * dark
        natv = grade(natv, (1.04, 1.0, 0.95), sat=1.05) if t < T_TILT[0] else natv
        bg = natv if bg is None else bg * (1 - tn) + natv * tn
    if t >= T_TOSPACE[0]:
        es = ss(prog(t, T_TOSPACE[0] + 0.25, T_TOSPACE[1] + 0.2))
        ea = frame_of('earth', t, EARTH_START)
        rise = (1 - sio(prog(t, T_TOSPACE[0], T_TOSPACE[1] + 0.6))) * 650   # Жер төменнен көтеріледі
        ea = shift_v(ea, rise)
        ea = ea + D['stars'][..., None] * np.clip(1 - ea.mean(-1, keepdims=True) * 6, 0, 1) * 0.9
        ea = blur(ea, 1.6, f=2) * 0.5 + ea * 0.5
        bg = ea if bg is None else bg * (1 - es) + ea * es
    return bg, sc, hx, hy

# ───────────── адам ─────────────
def scene_light(t):
    """(түс көбейткіші, контур жарығының түсі, күші, жарық бағыты dx,dy)"""
    n = ss(prog(t, *T_TONAT)); c = ss(prog(t, 4.1, 4.9)); s = ss(prog(t, *T_TOSPACE))
    mul = np.array([1, 1, 1.0])
    mul = mul * (1 - n) + np.array([1.07, 1.0, 0.9]) * n
    mul = mul * (1 - c) + np.array([1.02, 1.03, 1.08]) * c
    mul = mul * (1 - s) + np.array([0.82, 0.88, 1.0]) * s
    rimc = np.array([1.0, 0.85, 0.6]) * (1 - s) + np.array([0.85, 0.92, 1.0]) * s
    rim = 0.4 * n * (1 - c) + 0.2 * c * (1 - s) + 0.45 * s
    fill = np.array([0.0, 0.0, 0.0]) * (1 - s) + np.array([0.02, 0.05, 0.12]) * s
    return mul, rimc, rim, fill

def composite(t):
    bg, sc, hx, hy = background(t)
    bob = math.sin(t * 1.7) * 5 * ss(prog(t, 1.5, 2.5))
    rise = -14 * sio(prog(t, *T_TILT))
    # көтерілгенде жеңіл діріл, ғарышта салмақсыз баяу айналу
    shk = math.sin(math.pi * prog(t, T_TILT[0] - 0.1, T_TILT[1] + 0.3)) * 5
    jx = shk * (math.sin(t * 37) + 0.5 * math.sin(t * 61)); jy = shk * math.sin(t * 43 + 1)
    sp = sio(prog(t, T_TOSPACE[0], DUR))
    ang = math.radians(-3.0) * sp
    fy = -18 * sp
    rgb = warp(D['p_rgb'], sc, HEAD0[0], HEAD0[1], hx + jx, hy + bob + rise + jy + fy, ang=ang)
    a = warp(D['p_a'], sc, HEAD0[0], HEAD0[1], hx + jx, hy + bob + rise + jy + fy, cval=0.0, ang=ang)
    if t < T_TONAT[0]:
        return bg   # басында — түпнұсқа кадр (адам фонның ішінде)
    mul, rimc, rimk, fill = scene_light(t)
    rgb = rgb * mul + fill * (1 - rgb.mean(-1, keepdims=True))
    # контур жарығы (жоғары/артқы жақтан)
    if rimk > 0:
        k = 16
        sh = np.zeros_like(a); sh[k:] = a[:-k]
        rim = np.clip(a - sh, 0, 1) * a
        sh2 = np.zeros_like(a); sh2[:, 10:] = a[:, :-10]; sh3 = np.zeros_like(a); sh3[:, :-10] = a[:, 10:]
        rim = np.maximum(rim, np.clip(a - np.minimum(sh2, sh3), 0, 1) * a * 0.25)
        rim = gaussian_filter(rim, 3)
        rgb = rgb + rim[..., None] * rimc * rimk
    # light wrap — фон жарығы шеттерге сіңеді
    bgb = blur(bg, 18)
    wrap = blur((1 - a), 6, f=2) * a
    rgb = rgb * (1 - wrap[..., None] * 0.2) + bgb * wrap[..., None] * 0.2
    tn = ss(prog(t, *T_TONAT))
    out = bg * (1 - a[..., None]) + rgb * a[..., None]
    # ауысу кезінде түпнұсқамен жұмсақ араласу (тігісті жасыру)
    return out

def render(i):
    t = i / FPS
    img = composite(t)
    # ауысудағы жарқыл (экспозиция)
    fl = math.exp(-((t - 1.25) / 0.28) ** 2) * 0.35 + math.exp(-((t - 4.45) / 0.3) ** 2) * 0.25
    img = img + fl * np.array([1.0, 0.95, 0.88])
    # бұлттың ішінен өткенде алдыңғы тұман
    fog = math.exp(-((t - 4.35) / 0.32) ** 2) * 0.55
    if fog > 0.01:
        f = frame_of('clouds', t + 0.3, CLOUD_START)
        img = img * (1 - fog) + blur(f, 25) * fog * 1.05
    img = img * (1 - ss(prog(t, *T_FADE)))
    # виньетка + кино түйіршігі
    v = 1 - 0.22 * (((XX - W / 2) / W) ** 2 * 2 + ((YY - H / 2) / H) ** 2 * 2)
    img = img * v[..., None]
    rg = np.random.default_rng(i)
    grain = rg.normal(0, 0.012, (H // 2, W // 2, 1)).astype(np.float32).repeat(2, 0).repeat(2, 1)
    img = img + grain * (0.3 if t < 0.5 else 1.0)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()

def _init(wd): init(wd)

if __name__ == '__main__':
    wd = sys.argv[1]
    if len(sys.argv) > 2:
        init(wd)
        for tt in sys.argv[2].split(','):
            fr = np.frombuffer(render(int(round(float(tt) * FPS))), np.uint8).reshape(H, W, 3)
            Image.fromarray(fr).save(f'{wd}/test_{tt}.png')
        sys.exit()
    out = sys.stdout.buffer
    with Pool(4, initializer=_init, initargs=(wd,)) as pool:
        for b in pool.imap(render, range(N), chunksize=2):
            out.write(b)

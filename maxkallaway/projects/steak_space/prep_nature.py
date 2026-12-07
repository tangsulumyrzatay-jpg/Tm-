# Табиғат клипі: тік кадрға қию, сұр аспанды ашық күн аспанына ауыстыру, «алтын сағат» түсі.
# python3 prep_nature.py <in> <out.npy> <ss> <t> <crop_x(0..1)>
import sys, subprocess, numpy as np
from scipy.ndimage import gaussian_filter
src, out, ss, t, cx = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5])
W, H = 1080, 1920
vf = f"crop=ih*9/16:ih:(iw-ih*9/16)*{cx}:0,scale={W}:{H}:flags=lanczos,fps=60,format=rgb24"
raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', ss, '-t', t, '-i', src, '-vf', vf, '-f', 'rawvideo', '-'],
                     capture_output=True, check=True).stdout
n = len(raw) // (W * H * 3)
fr = np.frombuffer(raw[:n * W * H * 3], np.uint8).reshape(n, H, W, 3)
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
g = np.clip(YY / 1000, 0, 1)[..., None]
sky = np.array([0.26, 0.50, 0.86]) * (1 - g) + np.array([0.98, 0.86, 0.66]) * g
d = np.hypot(XX - 540, YY - 700)
sky = sky + np.array([1.0, 0.86, 0.55]) * (np.exp(-(d / 600) ** 2) * 0.55)[..., None]
arr = np.lib.format.open_memmap(out, mode='w+', dtype=np.uint8, shape=(n, H, W, 3))
for i in range(n):
    f = fr[i].astype(np.float32) / 255
    mx, mn = f.max(-1), f.min(-1)
    m = ((mx > 0.55) & ((mx - mn) < 0.13)).astype(np.float32)
    m *= (YY < 1150)
    m = np.maximum(m, (YY < 600).astype(np.float32))
    m = np.clip(gaussian_filter(m, 2.0) * 1.4 - 0.2, 0, 1)[..., None]
    # шөп: жылы, қанық, сәл жасылырақ
    lum = f.mean(-1, keepdims=True)
    gr = lum + (f - lum) * 1.25
    gr = gr * np.array([1.08, 1.04, 0.86])
    gr = np.clip(gr, 0, 1) ** 0.95
    # күн жақтан шашыраған жылы жарық (атмосфера)
    haze = np.exp(-(d / 900) ** 2)[..., None] * 0.18 * np.clip(1 - (YY - 900) / 800, 0, 1)[..., None]
    img = gr * (1 - m) + sky * m + haze * np.array([1.0, 0.85, 0.6])
    arr[i] = (np.clip(img, 0, 1) * 255).astype(np.uint8)
arr.flush(); print(out, n)

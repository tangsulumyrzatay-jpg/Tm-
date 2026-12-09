# Хук көрінетін cam кадрларына маска (әр 2-кадр, арасы интерполяция). argv: edit.py scratch_dir
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import timeline as tl, vio, mask
from PIL import Image
E = tl.load(sys.argv[1]); T = tl.TL(E); S = sys.argv[2]
out = f'{S}/masks'; os.makedirs(out, exist_ok=True)
t0 = T.out(*E.HOOK['big_at']) + E.TEXT_DELAY
for p in T.pieces:
    if p['kind'] != 'cam' or p['T1'] <= t0 or p['T0'] > T.out(*E.HOOK['small_at']) + 2: continue
    c = p['clip']; src = f"{S}/{E.SRC.get(c, 'dl2')}/{c}.MOV"
    gp = vio.grade_params(src, f'{S}/grade/{c}.json')
    vf = vio.geom(p['zoom'], E.CROP_Y.get(c, 0.42)) + ',' + vio.grade_vf(gp)
    f0 = int(round(p['T0'] * vio.FPS)); prev = None
    for i, fr in enumerate(vio.raw_frames(src, p['a'], p['b'] - p['a'], vf)):
        k = f0 + i
        if k / vio.FPS < t0 - 0.1: continue
        if i % 2 == 0 or k + 1 >= int(p['T1'] * vio.FPS):
            fp = f'{out}/{k:05d}.png'
            if os.path.exists(fp): prev = (k, np.asarray(Image.open(fp))); continue
            m = (mask.mask(f'{S}/models/birefnet_lite.onnx', fr) * 255).astype(np.uint8)
            Image.fromarray(m).save(fp)
            if prev is not None and k - prev[0] == 2:
                Image.fromarray(((prev[1].astype(np.uint16) + m) // 2).astype(np.uint8)).save(f'{out}/{k-1:05d}.png')
            prev = (k, m); print(k, flush=True)
print('done')

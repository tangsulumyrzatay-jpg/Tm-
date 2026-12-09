import subprocess, numpy as np, json, os
W, H, FPS = 1080, 1920, 30
def probe_dur(p):
    return float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', p]))
def raw_frames(path, a, dur, vf, w=W, h=H):
    cmd = ['ffmpeg', '-v', 'error', '-ss', f'{a:.3f}', '-i', path, '-t', f'{dur:.3f}', '-vf', vf + f',fps={FPS}',
           '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=w*h*3*4)
    n = w*h*3
    try:
        while True:
            b = p.stdout.read(n)
            if len(b) < n: break
            yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    finally:
        p.kill(); p.wait()
def geom(zoom, cy=0.42):
    # 1.0: тура 1080×1920; 1.2: ортаға (бетке жақын, cy) кесу, таза статикалық
    if not zoom or zoom == 1.0: return f'scale={W}:{H}:flags=lanczos'
    sw, sh = int(round(W*zoom/2)*2), int(round(H*zoom/2)*2)
    x, y = (sw-W)//2, int(round((sh-H)*cy))
    return f'scale={sw}:{sh}:flags=lanczos,crop={W}:{H}:{x}:{y}'
def grade_params(path, cache):
    if os.path.exists(cache): return json.load(open(cache))
    d = probe_dur(path); px = []
    for t in (0.25, 0.5, 0.75):
        fr = next(raw_frames(path, d*t, 0.2, 'scale=270:480', 270, 480)).reshape(-1, 3).astype(np.float32)
        px.append(fr)
    px = np.concatenate(px); L = px.mean(1)
    sat = px.max(1) - px.min(1)
    sel = (L > np.percentile(L, 60)) & (L < 250) & (sat < 40)   # бейтарап ашық беттер: қабырға, төбе, плитка
    m = px[sel].mean(0)
    g = m.mean() / m; g = np.clip(g, 0.92, 1.08)
    hi = np.percentile(L, 98)
    expo = float(np.clip(242 / max(hi, 1), 0.95, 1.15))
    r = dict(r=float(g[0]*expo), g=float(g[1]*expo), b=float(g[2]*expo), neutral=m.tolist(), hi=float(hi))
    json.dump(r, open(cache, 'w')); return r
def grade_vf(gp):
    return (f"colorchannelmixer=rr={gp['r']:.4f}:gg={gp['g']:.4f}:bb={gp['b']:.4f},"
            f"eq=contrast=1.04:saturation=1.07:gamma=1.02")
# v3: «4K» (~25%: CAS + жеңіл unsharp) және «Улучшение» (~25%: vibrance + контраст) сүзгілері, тек видео қабатына
ENHANCE = ',cas=strength=0.35,unsharp=5:5:0.3:5:5:0,vibrance=intensity=0.15,eq=contrast=1.05:gamma=0.99'

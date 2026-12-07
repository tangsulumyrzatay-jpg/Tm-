# ffmpeg арқылы клипті 1080x1920 60fps кадр массивіне (.npy, uint8) айналдырады.
# python3 prep_clip.py <in> <out.npy> <ss> <t> <vf-фильтр (scale/crop/pad... 1080x1920 беруі тиіс)>
import sys, subprocess, numpy as np
src, out, ss, t, vf = sys.argv[1:6]
W, H = 1080, 1920
cmd = ['ffmpeg', '-v', 'error', '-ss', ss, '-t', t, '-i', src, '-vf', vf + ',fps=60,format=rgb24', '-f', 'rawvideo', '-']
raw = subprocess.run(cmd, capture_output=True, check=True).stdout
n = len(raw) // (W * H * 3)
arr = np.lib.format.open_memmap(out, mode='w+', dtype=np.uint8, shape=(n, H, W, 3))
arr[:] = np.frombuffer(raw[:n * W * H * 3], np.uint8).reshape(n, H, W, 3)
arr.flush(); print(out, n, 'frames')

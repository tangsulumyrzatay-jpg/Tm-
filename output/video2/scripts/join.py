"""v5 visual: hard cuts inside sections, xfade transitions only between hook / body1 / body2 / CTA."""
import subprocess, sys
sys.path.insert(0, '/tmp/claude-0/s/058907017341/scratchpad/v2/scripts')
from edl import VIDEO, GROUPS
S = '/tmp/claude-0/s/058907017341/scratchpad/v2'
FPS, DT = 30, 0.30
TRANS = ['zoomin', 'hblur', 'fadewhite']
inputs, fc, outs = [], [], []
for i in range(len(VIDEO)): inputs += ['-i', f'{S}/work4/s{i:02d}.mp4']   # shots rendered with +DT tail
for g, idx in enumerate(GROUPS):
    labels = []
    for i in idx:
        d = VIDEO[i][2]
        keep = round(d * FPS) + (round(DT * FPS) if i == idx[-1] and g < len(GROUPS) - 1 else 0)
        fc.append(f'[{i}:v]trim=end_frame={keep},setpts=PTS-STARTPTS[t{i}]'); labels.append(f'[t{i}]')
    fc.append(''.join(labels) + f'concat=n={len(labels)}:v=1:a=0[g{g}]')
last, cut = '[g0]', 0.0
for g in range(1, len(GROUPS)):
    cut += sum(VIDEO[i][2] for i in GROUPS[g - 1])
    fc.append(f'{last}[g{g}]xfade=transition={TRANS[g-1]}:duration={DT}:offset={cut:.4f}[x{g}]'); last = f'[x{g}]'
subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', *inputs, '-filter_complex', ';'.join(fc), '-map', last,
                '-c:v', 'libx264', '-preset', 'fast', '-crf', '15', '-r', str(FPS), f'{S}/work4/visual5.mp4'], check=True)
print('ok')

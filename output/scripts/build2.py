"""Visual track v4: per-shot motion (Ken Burns / punch-in) + xfade transitions, timeline-preserving."""
import subprocess, sys, os
sys.path.insert(0, '/tmp/claude-0/s/058907017341/scratchpad/scripts')
from edl import VIDEO

S = '/tmp/claude-0/s/058907017341/scratchpad'
os.makedirs(f'{S}/work4', exist_ok=True)
FPS = 30
DT = 0.30
GRADE = "eq=contrast=1.06:saturation=1.12:brightness=0.01,colorbalance=rh=0.04:gh=0.01:bs=0.03"
# transition INTO shot i (i>=1)
TRANS = [None, 'zoomin', 'slideleft', 'fadewhite', 'smoothleft', 'circleopen', 'slideup', 'hblur',
         'smoothup', 'radial', 'zoomin', 'hblur', 'slideleft', 'fadewhite']
# motion per shot: (z_start, z_end, punch_at_local_sec or None)
MOTION = [(1.00, 1.06, None), (1.12, 1.00, None), (1.02, 1.06, 1.55), (1.00, 1.05, None), (1.00, 1.12, None),
          (1.05, 1.00, None), (1.00, 1.12, None), (1.12, 1.00, None), (1.00, 1.14, None), (1.12, 1.00, None),
          (1.00, 1.12, None), (1.10, 1.00, None), (1.00, 1.12, None), (1.00, 1.08, None)]

pieces = []
for i, (clip, a, d) in enumerate(VIDEO):
    ext = DT if i < len(VIDEO) - 1 else 0
    n = round((d + ext) * FPS)
    z0, z1, punch = MOTION[i]
    zexpr = f"{z0}+({z1}-{z0})*on/{n}"
    if punch is not None:  # fast ease-in punch to +12% at the keyword
        pf = round(punch * FPS)
        zexpr = f"if(lt(on,{pf}),{zexpr},{z1}+0.12*(1-pow(1-min(1,(on-{pf})/6),3)))"
    crop = "crop=1215:2160:1333:0," if clip == '8226' else ""
    vf = (f"{crop}scale=1620:2880:flags=lanczos,"
          f"zoompan=z='{zexpr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s=1080x1920:fps={FPS},"
          f"setsar=1,{GRADE},format=yuv420p")
    out = f'{S}/work4/s{i:02d}.mp4'
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-ss', str(a), '-i', f'{S}/dl/IMG_{clip}.MOV',
                    '-an', '-vf', vf, '-frames:v', str(n), '-r', str(FPS), '-c:v', 'libx264', '-preset', 'fast',
                    '-crf', '14', out], check=True)
    pieces.append((out, d))
    print('shot', i, clip, n, 'frames', flush=True)

# chain xfades; offset = original cut time so the voice stays in sync
inputs, fc, cut, last = [], [], 0.0, '[0:v]'
for i, (p, d) in enumerate(pieces):
    inputs += ['-i', p]
for i in range(1, len(pieces)):
    cut += pieces[i - 1][1]
    lbl = f'[x{i}]'
    fc.append(f"{last}[{i}:v]xfade=transition={TRANS[i]}:duration={DT}:offset={cut:.4f}{lbl}")
    last = lbl
subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', *inputs, '-filter_complex', ';'.join(fc),
                '-map', last, '-c:v', 'libx264', '-preset', 'fast', '-crf', '15', '-r', str(FPS),
                f'{S}/work4/visual.mp4'], check=True)
print('done')

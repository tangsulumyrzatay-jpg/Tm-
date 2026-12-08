"""Visual track v4: per-shot motion (Ken Burns / punch-in) + xfade transitions, timeline-preserving."""
import subprocess, sys, os
sys.path.insert(0, '/tmp/claude-0/s/058907017341/scratchpad/v2/scripts')
from edl import VIDEO

S = '/tmp/claude-0/s/058907017341/scratchpad/v2'
os.makedirs(f'{S}/work4', exist_ok=True)
FPS = 30
DT = 0.30
GRADE = "eq=contrast=1.06:saturation=1.12:brightness=0.01,colorbalance=rh=0.04:gh=0.01:bs=0.03"
MOTION = [(1.00, 1.05, None), (1.00, 1.12, None), (1.12, 1.00, None), (1.02, 1.05, 0.91),
          (1.00, 1.05, None), (1.00, 1.12, None), (1.05, 1.00, None),
          (1.00, 1.12, None), (1.12, 1.00, None), (1.00, 1.12, None), (1.10, 1.00, None),
          (1.00, 1.12, None), (1.12, 1.00, None), (1.00, 1.12, None), (1.10, 1.00, None),
          (1.00, 1.08, None)]
pieces = []
for i, (clip, a, d) in enumerate(VIDEO):
    ext = DT if i < len(VIDEO) - 1 else 0
    n = round((d + ext) * FPS)
    z0, z1, punch = MOTION[i]
    zexpr = f"{z0}+({z1}-{z0})*on/{n}"
    if punch is not None:  # fast ease-in punch to +12% at the keyword
        pf = round(punch * FPS)
        zexpr = f"if(lt(on,{pf}),{zexpr},{z1}+0.12*(1-pow(1-min(1,(on-{pf})/6),3)))"
    crop = ""
    vf = (f"{crop}scale=1620:2880:flags=lanczos,"
          f"zoompan=z='{zexpr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s=1080x1920:fps={FPS},"
          f"setsar=1,{GRADE},format=yuv420p")
    out = f'{S}/work4/s{i:02d}.mp4'
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-ss', str(a), '-i', f'{S}/dl/IMG_{clip}.MOV',
                    '-an', '-vf', vf, '-frames:v', str(n), '-r', str(FPS), '-c:v', 'libx264', '-preset', 'fast',
                    '-crf', '14', out], check=True)
    pieces.append((out, d))
    print('shot', i, clip, n, 'frames', flush=True)

print('shots done')

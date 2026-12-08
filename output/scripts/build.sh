#!/bin/bash
# Build the visual track pieces + the voice track for the reel.
set -e
S=/tmp/claude-0/s/058907017341/scratchpad
cd $S
mkdir -p work
G="fps=30,setsar=1,eq=contrast=1.06:saturation=1.12:brightness=0.01,colorbalance=rh=0.04:gh=0.01:bs=0.03,format=yuv420p"
python3 -I - > work/video.txt <<'EOF'
import sys; sys.path.insert(0, '/tmp/claude-0/s/058907017341/scratchpad/scripts')
from edl import VIDEO
for i, (c, a, d) in enumerate(VIDEO): print(i, c, a, d)
EOF
: > work/concat.txt
while read i c a d; do
  if [ "$c" = "8226" ]; then CROP="crop=1215:2160:1333:0,"; else CROP=""; fi
  ffmpeg -nostdin -v error -y -ss $a -i dl/IMG_$c.MOV -t $d -an -vf "${CROP}scale=1080:1920:flags=lanczos,$G" \
     -frames:v $(python3 -c "print(round($d*30))") -c:v libx264 -preset fast -crf 15 -r 30 work/p$i.mp4
  echo "file 'p$i.mp4'" >> work/concat.txt
done < work/video.txt
ffmpeg -v error -y -f concat -safe 0 -i work/concat.txt -c copy work/visual.mp4

# voice: noise reduction -> voice isolation (speech band + dialogue enhance) -> 300% volume
A="aresample=48000,aformat=channel_layouts=stereo,highpass=f=90,lowpass=f=8000,afftdn=nr=20:nf=-38:tn=1,dialoguenhance=original=0.2:enhance=2,volume=3.0,alimiter=limit=0.95:attack=3:release=60"
python3 -I - > work/audio.txt <<'EOF'
import sys; sys.path.insert(0, '/tmp/claude-0/s/058907017341/scratchpad/scripts')
from edl import AUDIO
for c, a, b in AUDIO: print(c, a, b)
EOF
IN=""; F=""; n=0
while read c a b; do
  IN="$IN -i dl/IMG_$c.MOV"
  F="$F[$n:a:0]atrim=$a:$b,asetpts=PTS-STARTPTS,afade=t=in:d=0.03,afade=t=out:st=$(python3 -c "print($b-$a-0.05)"):d=0.05[a$n];"
  n=$((n+1))
done < work/audio.txt
ffmpeg -v error -y $IN -filter_complex "${F}[a0][a1][a2][a3]concat=n=4:v=0:a=1,$A,apad=pad_dur=3[out]" -map "[out]" -c:a pcm_s16le work/voice.wav
ffprobe -v error -show_entries format=duration -of csv=p=0 work/visual.mp4
ffprobe -v error -show_entries format=duration -of csv=p=0 work/voice.wav

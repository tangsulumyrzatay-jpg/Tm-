# Дауыс: кесінділер → компрессия → +presence → loudnorm -14 LUFS / TP -1.5; + музыка + SFX
import sys, os, json, subprocess, numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(__file__))
import timeline as tl, music, sfx
SR = 48000
def loud(path):
    r = subprocess.run(['ffmpeg', '-hide_banner', '-i', path, '-af', 'ebur128=peak=true', '-f', 'null', '-'], capture_output=True, text=True).stderr
    I = float(r.split('Integrated loudness:')[1].split('I:')[1].split('LUFS')[0]); P = float(r.split('True peak:')[1].split('Peak:')[1].split('dBFS')[0])
    return I, P
def build(edit, S, events, out_wav, sections=None):
    E = tl.load(edit); T = tl.TL(E)
    n = int(np.ceil(T.dur*SR)); v = np.zeros(n); raw = np.zeros(n)
    for p in T.pieces:
        c = p['clip'][4:]
        y, _ = sf.read(f'{S}/aud/{c}_clean.wav')
        seg = y[int(p['a']*SR):int(p['b']*SR)].copy()
        f = int(0.012*SR); seg[:f] *= np.linspace(0, 1, f); seg[-f:] *= np.linspace(1, 0, f)
        i = int(round(p['T0']*SR)); v[i:i+len(seg)] += seg[:n-i]
        r0, _ = sf.read(f'{S}/aud/{c}.wav'); r0 = r0.mean(1)
        rs = np.interp(np.arange(len(seg))*44100/SR + p['a']*44100, np.arange(len(r0)), r0); raw[i:i+len(rs)] += rs[:n-i]
    sf.write(f'{S}/mix_voice_pre.wav', v.astype(np.float32), SR); sf.write(f'{S}/mix_raw.wav', raw.astype(np.float32), SR)
    I0, P0 = loud(f'{S}/mix_raw.wav')
    chain = 'acompressor=threshold=-26dB:ratio=3:attack=6:release=90:makeup=4dB,equalizer=f=3200:t=q:w=1.2:g=2.5,equalizer=f=220:t=q:w=1:g=-1.5'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', f'{S}/mix_voice_pre.wav', '-af', chain, f'{S}/mix_voice_c.wav'], check=True)
    st = subprocess.run(['ffmpeg', '-hide_banner', '-i', f'{S}/mix_voice_c.wav', '-af', 'loudnorm=I=-14:TP=-1.5:LRA=9:print_format=json', '-f', 'null', '-'], capture_output=True, text=True).stderr
    j = json.loads(st[st.rindex('{'):st.rindex('}')+1])
    ln = f"loudnorm=I=-14:TP=-1.5:LRA=9:measured_I={j['input_i']}:measured_TP={j['input_tp']}:measured_LRA={j['input_lra']}:measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true"
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', f'{S}/mix_voice_c.wav', '-af', ln + ',aresample=48000', f'{S}/mix_voice.wav'], check=True)
    vo, _ = sf.read(f'{S}/mix_voice.wav'); vo = np.pad(vo, (0, max(0, n-len(vo))))[:n]
    if sections: m, minfo = music.make_v4(T.dur, *sections); print('music', minfo, flush=True)
    else: m = music.make(T.dur)
    m = np.pad(m, (0, max(0, n - len(m))))[:n]
    m = m * 10**((-29 - lufs_np(m)) / 20)       # музыка ≈ -29 LUFS (дауыстан ~15 дБ төмен)
    fx = np.zeros(n)
    for t, k in events:
        s = sfx.KIND[k](); i = int(t*SR); j2 = min(n, i+len(s)); fx[i:j2] += s[:j2-i]
    fx *= 10**(-9/20)   # v5: SFX 11 дБ қаттырақ (бұрын естілмеді)
    mix = vo + m + fx
    fe = int(0.25*SR); mix[-fe:] *= np.linspace(1, 0, fe)   # соңғы 0,25 с жұмсақ fade
    pk = np.abs(mix).max()
    if pk > 0.89: mix *= 0.89/pk
    sf.write(out_wav, mix.astype(np.float32), SR, subtype='FLOAT')
    I1, P1 = loud(f'{S}/mix_voice.wav'); I2, P2 = loud(out_wav)
    return dict(raw_I=I0, raw_TP=P0, voice_I=I1, voice_TP=P1, mix_I=I2, mix_TP=P2, gain_pct=round(100*10**((I1-I0)/20)))
def lufs_np(x):
    sf.write('/tmp/claude-0/s/770095329348/scratchpad/_m.wav', x.astype(np.float32), SR)
    return loud('/tmp/claude-0/s/770095329348/scratchpad/_m.wav')[0]
if __name__ == '__main__':
    print(build(sys.argv[1], sys.argv[2], [], sys.argv[3]))

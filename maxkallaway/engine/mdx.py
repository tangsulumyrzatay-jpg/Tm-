# MDX-Net (Kim Vocal 2) vocal isolation, numpy STFT matching torch.stft(center=True, hann periodic)
import sys, numpy as np, soundfile as sf, onnxruntime as ort
N_FFT, HOP, DIM_F, DIM_T = 7680, 1024, 3072, 256
NB = N_FFT // 2 + 1
CH = HOP * (DIM_T - 1)
TRIM = N_FFT // 2
GEN = CH - 2 * TRIM
win = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
def stft(x):  # x [n] len CH
    xp = np.pad(x, (N_FFT // 2, N_FFT // 2), mode='reflect')
    fr = np.lib.stride_tricks.sliding_window_view(xp, N_FFT)[::HOP][:DIM_T]
    return np.fft.rfft(fr * win, axis=1).T  # [NB, T]
def istft(S):  # S [NB, T]
    fr = np.fft.irfft(S.T, n=N_FFT, axis=1) * win
    out = np.zeros(N_FFT + HOP * (S.shape[1] - 1)); wsum = np.zeros_like(out)
    for i, f in enumerate(fr):
        out[i*HOP:i*HOP+N_FFT] += f; wsum[i*HOP:i*HOP+N_FFT] += win**2
    out /= np.maximum(wsum, 1e-8)
    return out[N_FFT//2: N_FFT//2 + CH]
sess = ort.InferenceSession(sys.argv[1], providers=['CPUExecutionProvider'])
x, sr = sf.read(sys.argv[2], always_2d=True); x = x.T.astype(np.float32)  # [2, n]
assert sr == 44100
n = x.shape[1]
pad = GEN - n % GEN
mix = np.concatenate([np.zeros((2, TRIM)), x, np.zeros((2, pad)), np.zeros((2, TRIM))], 1)
outs = []
for i in range(0, n + pad, GEN):
    seg = mix[:, i:i + CH]
    spec = np.zeros((1, 4, DIM_F, DIM_T), np.float32)
    for c in range(2):
        S = stft(seg[c])[:DIM_F]
        spec[0, 2*c] = S.real; spec[0, 2*c+1] = S.imag
    o = sess.run(None, {'input': spec})[0][0]
    res = []
    for c in range(2):
        S = np.zeros((NB, DIM_T), complex); S[:DIM_F] = o[2*c] + 1j*o[2*c+1]
        res.append(istft(S)[TRIM:-TRIM])
    outs.append(np.stack(res))
voc = np.concatenate(outs, 1)[:, :n] * 1.009
sf.write(sys.argv[3], voc.T, sr, subtype='FLOAT')
print(sys.argv[3], 'voc rms', float(np.sqrt((voc**2).mean())), 'mix rms', float(np.sqrt((x**2).mean())), 'resid rms', float(np.sqrt(((x-voc)**2).mean())))

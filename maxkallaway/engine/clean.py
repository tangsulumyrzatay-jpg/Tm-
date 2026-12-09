# MDX вокалы → спектрлік шумоподав → HPF → моно 48k. argv: in_voc.wav out.wav
import sys, numpy as np, soundfile as sf, noisereduce as nr
from scipy.signal import butter, sosfilt, resample_poly
x, sr = sf.read(sys.argv[1], always_2d=True); x = x.mean(1)
h = int(sr*0.02); n = len(x)//h
r = np.sqrt((x[:n*h].reshape(n, h)**2).mean(1))
q = r < np.percentile(r, 12)
noise = np.concatenate([x[i*h:(i+1)*h] for i in np.where(q)[0]])
y = nr.reduce_noise(y=x, sr=sr, y_noise=noise, stationary=True, prop_decrease=0.85, n_fft=2048)
y = sosfilt(butter(2, 75, 'hp', fs=sr, output='sos'), y)
y = resample_poly(y, 160, 147)  # 44100 → 48000
sf.write(sys.argv[2], y.astype(np.float32), 48000, subtype='FLOAT')
r2 = np.sqrt((y[:len(y)//960*960].reshape(-1, 960)**2).mean(1))
print(sys.argv[2], 'quiet dB %.1f  loud dB %.1f' % (20*np.log10(np.percentile(r2, 10)+1e-9), 20*np.log10(np.percentile(r2, 80))))

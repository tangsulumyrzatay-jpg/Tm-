# Жұмсақ SFX (синтез): pop, click, ding, whoosh, kaching, sparkle, jingle. Жарқыл/шок дыбыстар жоқ.
import numpy as np
from scipy.signal import butter, sosfilt
SR = 48000
R = np.random.default_rng(3)
def _t(d): return np.arange(int(d*SR))/SR
def _bell(f, d, dec, idx=1.5, ratio=3.5):
    t = _t(d); return np.sin(2*np.pi*f*t + idx*np.exp(-t*8)*np.sin(2*np.pi*f*ratio*t)) * np.exp(-t*dec)
def pop():
    t = _t(0.09); f = 520 + 380*(1-np.exp(-t*60))
    return np.sin(2*np.pi*np.cumsum(f)/SR) * np.exp(-t*45) * 0.5
def click():
    t = _t(0.03)
    x = np.sin(2*np.pi*1800*t)*np.exp(-t*260) + 0.3*R.standard_normal(len(t))*np.exp(-t*500)
    return x/np.abs(x).max()*0.35
def ding(): return _bell(1318.5, 1.0, 4.5, 1.2, 2.8) * 0.35
def whoosh(d=0.38):
    n = int(d*SR); x = R.standard_normal(n); out = np.zeros(n); hop = 480
    for i in range(0, n, hop):
        u = i/n; fc = 500 + 2600*u
        sos = butter(2, [fc*0.7, fc*1.3], 'bp', fs=SR, output='sos'); out[i:i+hop] = sosfilt(sos, x[max(0, i-2000):i+hop])[-len(out[i:i+hop]):]
    env = np.sin(np.pi*np.linspace(0, 1, n))**2
    return out*env/np.abs(out).max()*0.45
def kaching():
    s = np.zeros(int(0.9*SR))
    for dt, f in ((0.0, 2093.0), (0.07, 2637.0)):
        b = _bell(f, 0.8, 6, 2.0, 2.76); i = int(dt*SR); s[i:i+len(b)] += b[:len(s)-i]
    nz = R.standard_normal(int(0.05*SR)) * np.exp(-_t(0.05)*90); s[:len(nz)] += sosfilt(butter(2, 3000, 'hp', fs=SR, output='sos'), nz)*0.5
    return s/np.abs(s).max()*0.4
def sparkle():
    s = np.zeros(int(1.0*SR)); notes = [2093, 2349, 2637, 3136, 3520, 4186, 3136, 4186]
    for k, f in enumerate(notes):
        b = _bell(f, 0.5, 9, 1.0, 3.0)*(0.6+0.4*R.random()); i = int((k*0.055 + R.normal(0, 0.006))*SR); i = max(0, i); s[i:i+len(b)] += b[:len(s)-i]
    return s/np.abs(s).max()*0.28
def jingle(d=0.55):
    n = int(d*SR); s = np.zeros(n); hp = butter(4, [5000, 11000], 'bp', fs=SR, output='sos')
    for _ in range(45):
        i = int(R.random()**1.6*(n-3000)); L = int(0.03*SR); b = sosfilt(hp, R.standard_normal(L))*np.exp(-_t(0.03)*120)
        b += 0.4*np.sin(2*np.pi*(6000+3000*R.random())*_t(0.03))*np.exp(-_t(0.03)*150); s[i:i+L] += b[:n-i]
    s *= np.exp(-np.linspace(0, 3, n)); return s/np.abs(s).max()*0.3
def _mar(f, d=0.35):
    t = _t(d); return (np.sin(2*np.pi*f*t) + 0.35*np.sin(2*np.pi*4*f*t)*np.exp(-t*40)) * np.exp(-t*14)
def num():   # сан айтылғанда: маримба, екі нота жоғары
    s = np.zeros(int(0.45*SR)); a = _mar(1046.5); b = _mar(1568.0); s[:len(a)] += a; i = int(0.07*SR); s[i:i+len(b)] += b[:len(s)-i]
    return s/np.abs(s).max()*0.38
def success():   # сөйлем соңы (қатысасыз): үш нота аккорды
    s = np.zeros(int(1.0*SR))
    for k, f in enumerate((1046.5, 1318.5, 1568.0)):
        b = _bell(f, 0.9, 5.5, 1.0, 2.0); i = int(k*0.06*SR); s[i:i+len(b)] += b[:len(s)-i]
    return s/np.abs(s).max()*0.32
def chime():   # финал: қоңырау аккорды + сылдырмақ
    s = np.zeros(int(1.8*SR))
    for f in (1046.5, 1318.5, 1568.0, 2093.0):
        b = _bell(f, 1.8, 2.2, 1.4, 3.5); s[:len(b)] += b
    j = jingle(0.6); s[:len(j)] += j*2.0
    return s/np.abs(s).max()*0.32
def impact():   # хук шыққанда: жұмсақ төмен соққы
    t = _t(0.7); f = 38 + 70*np.exp(-t*18)
    s = np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t*5.5)
    nz = sosfilt(butter(2, 1800, 'lp', fs=SR, output='sos'), R.standard_normal(len(t)))*np.exp(-t*30)*0.35
    x = s + nz; return x/np.abs(x).max()*0.55
def riser(d=1.1):   # хукқа дейін көтерілу
    n = int(d*SR); x = R.standard_normal(n); out = np.zeros(n); hop = 480
    for i in range(0, n, hop):
        fc = 400 + 5000*(i/n)**2; sos = butter(2, [fc*0.75, fc*1.25], 'bp', fs=SR, output='sos')
        seg = sosfilt(sos, x[max(0, i-2000):i+hop]); out[i:i+hop] = seg[-len(out[i:i+hop]):]
    out *= np.linspace(0, 1, n)**2; return out/np.abs(out).max()*0.25
def ping():   # Instagram/TikTok: хабарлама
    s = np.zeros(int(0.6*SR))
    for dt, f in ((0, 1760.0), (0.09, 2349.3)):
        b = _bell(f, 0.5, 10, 0.6, 2.0); i = int(dt*SR); s[i:i+len(b)] += b[:len(s)-i]
    return s/np.abs(s).max()*0.4
def tick():   # мәтін шыққанда: ағаш блок
    t = _t(0.08); x = np.sin(2*np.pi*1250*t)*np.exp(-t*70) + 0.5*np.sin(2*np.pi*2600*t)*np.exp(-t*120)
    return x/np.abs(x).max()*0.4
KIND = dict(impact=impact, riser=riser, ping=ping, tick=tick, num=num, success=success, chime=chime, pop=pop, click=click, ding=ding, whoosh=whoosh, kaching=kaching, sparkle=sparkle, jingle=jingle)

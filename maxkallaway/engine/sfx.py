# Жұмсақ SFX (синтез): pop, click, ding. Жарқыл/whoosh жоқ.
import numpy as np
SR = 48000
def pop():
    t = np.arange(int(0.09*SR))/SR; f = 520 + 380*(1-np.exp(-t*60))
    return np.sin(2*np.pi*np.cumsum(f)/SR) * np.exp(-t*45) * 0.5
def click():
    t = np.arange(int(0.03*SR))/SR
    return (np.sin(2*np.pi*1800*t)*np.exp(-t*260) + 0.3*np.random.default_rng(1).standard_normal(len(t))*np.exp(-t*500)) * 0.45
def ding():
    t = np.arange(int(1.0*SR))/SR; f = 1318.5
    return (np.sin(2*np.pi*f*t + 1.2*np.exp(-t*8)*np.sin(2*np.pi*f*2.8*t)) * np.exp(-t*4.5)) * 0.35
KIND = dict(pop=pop, click=click, ding=ding)

import importlib.util
FPS = 30
def load(path):
    s = importlib.util.spec_from_file_location('edit', path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
class TL:
    def __init__(self, E):
        self.E = E; t = 0.0; self.pieces = []
        for c, a, b, kind, z in E.PIECES:
            self.pieces.append(dict(clip=c, a=a, b=b, kind=kind, zoom=z, T0=t, T1=t + b - a)); t += b - a
        self.dur = t
        self.words = []
        for c, s, w, k in E.WORDS:
            T = self.out(c, s)
            if T is None: raise ValueError(f'word {w} @{c}:{s} not in pieces')
            self.words.append(dict(text=w, key=bool(k), T=T, show=T + E.TEXT_DELAY, clip=c, src=s))
    def out(self, clip, s):
        for p in self.pieces:
            if p['clip'] == clip and p['a'] - 1e-6 <= s <= p['b'] + 1e-6: return p['T0'] + max(0.0, s - p['a'])
        return None
    def piece_at(self, T):
        for p in self.pieces:
            if p['T0'] <= T < p['T1']: return p
        return self.pieces[-1]

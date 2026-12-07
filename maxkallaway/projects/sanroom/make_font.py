"""Jost (Futura PT-ге ең жақын еркін қаріп) ExtraBold статикалық нұсқасын жасап,
жетіспейтін қазақ бас әріптерін (Ә Ғ Қ Ң Ө Ұ Ү Һ І) бар глифтерден құрастырады.
Қолдану: python3 make_font.py Jost-var.ttf JostKZ-ExtraBold.ttf [800]
"""
import sys

from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont
from fontTools.ttLib.removeOverlaps import removeOverlaps
from fontTools.varLib import instancer


def main(src, dst, wght=800):
    f = instancer.instantiateVariableFont(TTFont(src), {'wght': wght})
    gs = f.getGlyphSet()
    glyf, hmtx, cmap = f['glyf'], f['hmtx'], f.getBestCmap()

    def name(ch):
        return cmap[ord(ch)]

    def bounds(g):
        bp = BoundsPen(f.getGlyphSet())
        f.getGlyphSet()[g].draw(bp)
        return bp.bounds

    new = []
    cap = bounds(name('H'))[3]
    # тік сызық жуандығы: I әрпінің ені
    x0, _, x1, _ = bounds(name('I'))
    stem = x1 - x0
    # Ц әрпінің астыңғы құйрығының тереңдігі
    desc = bounds(name('Ц'))[1]

    def rect(pen, a, b, c, d):          # Jost сыртқы контурларымен бір бағытта (сағат тіліне қарсы)
        pen.moveTo((a, b)); pen.lineTo((c, b)); pen.lineTo((c, d)); pen.lineTo((a, d)); pen.closePath()

    def build(newch, base, extra=None, transform=None, adv=None):
        rec = DecomposingRecordingPen(gs)
        gs[name(base)].draw(rec)
        pen = TTGlyphPen(None)
        rec.replay(TransformPen(pen, transform) if transform else pen)
        if extra:
            extra(pen)
        gname = f'uni{ord(newch):04X}'
        glyf[gname] = pen.glyph()
        f.setGlyphOrder(f.getGlyphOrder() + [gname]) if gname not in f.getGlyphOrder() else None
        hmtx[gname] = (adv or hmtx[name(base)][0], 0)
        new.append(gname)
        for t in f['cmap'].tables:
            if t.isUnicode():
                t.cmap[ord(newch)] = gname

    # Қ, Ң: оң жақ төменгі бұрышқа құйрық
    for ch, base in (('Қ', 'К'), ('Ң', 'Н')):
        bx0, _, bx1, _ = bounds(name(base))
        build(ch, base, lambda p, bx1=bx1: rect(p, bx1 - stem, desc, bx1, stem * 0.5))
    # Ғ: Г тұлғасына көлденең сызық
    gx0, _, gx1, _ = bounds(name('Г'))
    build('Ғ', 'Г', lambda p: rect(p, gx0 - stem * 0.45, cap * 0.40, gx0 + stem * 2.4, cap * 0.40 + stem * 0.62))
    # Ө: О ортасына көлденең сызық
    ox0, _, ox1, _ = bounds(name('О'))
    build('Ө', 'О', lambda p: rect(p, ox0 + stem * 0.5, cap * 0.5 - stem * 0.31, ox1 - stem * 0.5, cap * 0.5 + stem * 0.31))
    # Ү = Y, Ұ = Y + көлденең сызық
    build('Ү', 'Y')
    yx0, _, yx1, _ = bounds(name('Y'))
    mid = (yx0 + yx1) / 2
    build('Ұ', 'Y', lambda p: rect(p, mid - stem * 1.55, cap * 0.30, mid + stem * 1.55, cap * 0.30 + stem * 0.62))
    # І = I, Һ = h (бас әріп биіктігіне)
    build('І', 'I')
    hx = bounds(name('h'))[3]
    build('Һ', 'h', transform=(cap / hx, 0, 0, cap / hx, 0, 0), adv=int(hmtx[name('h')][0] * cap / hx))
    # Ә: e әрпін 180° бұрып, бас әріп өлшеміне үлкейту
    ex0, ey0, ex1, ey1 = bounds(name('e'))
    s = cap / (ey1 - ey0)
    adv = int(hmtx[name('e')][0] * s)
    build('Ә', 'e', transform=(-s, 0, 0, -s, (ex1 + ex0) * s / 2 + adv / 2, ey1 * s), adv=adv)

    removeOverlaps(f, new)
    for g in new:
        glyf[g].recalcBounds(glyf)
        hmtx[g] = (hmtx[g][0], glyf[g].xMin)
    # атауы: libass үшін бөлек отбасы
    for rec in f['name'].names:
        if rec.nameID in (1, 16):
            rec.string = 'Jost KZ'
        elif rec.nameID in (2, 17):
            rec.string = 'ExtraBold'
        elif rec.nameID == 4:
            rec.string = 'Jost KZ ExtraBold'
        elif rec.nameID == 6:
            rec.string = 'JostKZ-ExtraBold'
    f['OS/2'].usWeightClass = wght
    f.save(dst)
    print('ok', dst, 'cap', cap, 'stem', stem, 'desc', desc)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 800)

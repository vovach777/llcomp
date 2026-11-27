# Same synthetic crosses (cross_synth.py), two 5/3 levels. For HL0 / LH0 / HH0 (finest level): the child |coefficient|
# in black (lg2), with the parent |coefficient| (same orientation, next level, at (x/2, y/2)) laid over it
# semi-transparent, white -> red (lg2). usage: python3 cross_parent.py out.png
import sys, numpy as np
from PIL import Image, ImageDraw
src = open(__file__.replace('cross_parent.py', 'cross_synth.py')).read()
exec(src.split('def signed_rgb')[0])            # lift_fwd, dwt2, the test image `img`, level 1 bands
LL2, HL2, LH2, HH2 = dwt2(LL)                     # level 2 from LL of level 1
def lg(a, vmax): return np.clip(np.log2(np.abs(a) + 1) / np.log2(vmax + 1), 0, 1)
S = 3; N2 = HL.shape[0] * S
def panel(child, parent):
    c = lg(child, max(1, np.abs(child).max())).repeat(S, 0).repeat(S, 1)
    p = lg(parent, max(1, np.abs(parent).max())).repeat(2 * S, 0).repeat(2 * S, 1)[:N2, :N2]
    base = np.stack([255 * (1 - c)] * 3, -1)                       # child: white -> black
    red = np.stack([np.full_like(p, 255), 255 * (1 - p), 255 * (1 - p)], -1)   # parent: white -> red
    al = (0.45 * p)[..., None]                                       # transparent where the parent is 0
    return (base * (1 - al) + red * al).astype(np.uint8)
tiles = [('HL0 + parent HL1', panel(HL, HL2)), ('LH0 + parent LH1', panel(LH, LH2)), ('HH0 + parent HH1', panel(HH, HH2))]
pad, top = 12, 22; Wt = N2 + pad
out = Image.new('RGB', (pad + Wt * 3, pad + N2 + top + 40), 'white'); dr = ImageDraw.Draw(out)
for i, (name, a) in enumerate(tiles):
    x = pad + i * Wt; dr.text((x, pad), name, fill='black'); out.paste(Image.fromarray(a), (x, pad + top))
dr.text((pad, pad + top + N2 + 8), 'child |coef| black (lg2); parent |coef| red, 45% opacity at max (lg2); both upscaled to the same grid', fill='black')
out.save(sys.argv[1])
for n, c, p in (('HL', HL, HL2), ('LH', LH, LH2), ('HH', HH, HH2)):
    pu = np.abs(p).repeat(2, 0).repeat(2, 1)[:c.shape[0], :c.shape[1]]; nz = c != 0
    print('%s: child nonzero %.1f%%, of them parent nonzero %.1f%%; parent nonzero over child zero %.1f%%' % (n, 100 * nz.mean(), 100 * (pu[nz] > 0).mean(), 100 * (pu[~nz] > 0).mean()))

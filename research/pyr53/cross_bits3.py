# Synthetic crosses (cross_synth.py), two 5/3 levels. For HL0 / LH0 / HH0: the 3-bit context of every child drawn as a
# colour (bit 0 = own parent contour -> red, bit 1 / bit 2 = the other two orientations' parents contour -> green / blue,
# additive), child |coef| on top as dark dots. "Contour" = |P| >= 2, gradient = |P| <= 1.
# usage: python3 cross_bits3.py out.png
import sys, numpy as np
from PIL import Image, ImageDraw
exec(open(__file__.replace('cross_bits3.py', 'cross_synth.py')).read().split('def signed_rgb')[0])
LL2, HL2, LH2, HH2 = dwt2(LL)
T = 2; S = 3; P2 = {1: HL2, 2: LH2, 3: HH2}; C1 = {1: HL, 2: LH, 3: HH}; name = {1: 'HL0', 2: 'LH0', 3: 'HH0'}
def up(a, h, w): return np.abs(a).repeat(2, 0).repeat(2, 1)[:h, :w]
def panel(b):
    c = C1[b]; h, w = c.shape; oth = [o for o in (1, 2, 3) if o != b]
    b0 = up(P2[b], h, w) >= T; b1 = up(P2[oth[0]], h, w) >= T; b2 = up(P2[oth[1]], h, w) >= T
    rgb = np.full((h, w, 3), 255.0)
    rgb[b0] -= [0, 110, 110]; rgb[b1] -= [110, 0, 110]; rgb[b2] -= [110, 110, 0]      # red / green / blue tints, additive
    a = np.clip(np.log2(np.abs(c) + 1) / np.log2(np.abs(c).max() + 1), 0, 1)
    rgb = rgb * (1 - 0.85 * a[..., None])                                               # child |coef| darkens
    big = rgb.clip(0, 255).astype(np.uint8).repeat(S, 0).repeat(S, 1)
    return big, oth
pad, top = 12, 22; N2 = HL.shape[0] * S; Wt = N2 + pad
out = Image.new('RGB', (pad + Wt * 3, pad + N2 + top + 60), 'white'); dr = ImageDraw.Draw(out)
for i, b in enumerate((1, 2, 3)):
    a, oth = panel(b); x = pad + i * Wt
    dr.text((x, pad), '%s: red = own parent %s1, green = %s1, blue = %s1' % (name[b], name[b][:2], name[oth[0]][:2], name[oth[1]][:2]), fill='black')
    out.paste(Image.fromarray(a), (x, pad + top))
dr.text((pad, pad + top + N2 + 8), 'contour = |parent| >= %d (gradient = -1 0 1); colours add: yellow = red+green, magenta = red+blue, cyan = green+blue, grey = all three\nchild |coef| darkens the cell (lg2)' % T, fill='black')
out.save(sys.argv[1])

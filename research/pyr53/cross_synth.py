# Synthetic "cross" texture through one level of the integer 5/3 (JPEG 2000 reversible, symmetric extension):
# LL, HL (horizontal high-pass = vertical edges), LH (vertical high-pass = horizontal edges), HH, drawn with the lab's
# colour map: + white -> red, - white -> blue, lg2 scale. usage: python3 cross_synth.py out.png
import sys, numpy as np
from PIL import Image, ImageDraw

def lift_fwd(x):  # along the last axis
    x = x.astype(np.int64); e, o = x[..., 0::2], x[..., 1::2]
    en = np.concatenate([e[..., 1:], e[..., -1:]], axis=-1)[..., :o.shape[-1]]   # right even neighbour, symmetric
    d = o - ((e[..., :o.shape[-1]] + en) >> 1)
    dp = np.concatenate([d[..., :1], d], axis=-1)[..., :e.shape[-1]]             # d[i-1] (d[-1] = d[0])
    dn = np.concatenate([d, d[..., -1:]], axis=-1)[..., :e.shape[-1]]            # d[i]
    s = e + ((dp + dn + 2) >> 2)
    return s, d

def dwt2(img):
    L, H = lift_fwd(img)                           # rows: horizontal low / high
    LL, LH = (a.T for a in lift_fwd(L.T))          # columns of L: vertical low / high
    HL, HH = (a.T for a in lift_fwd(H.T))
    return LL, HL, LH, HH

N = 256; img = np.full((N, N), 100, np.int64)
# crosses of thickness 1, 2, 3, 6, each at an even and an odd position (phase matters for the 2:1 split)
for row, t in enumerate((1, 2, 3, 6)):
    for col, ph in enumerate((0, 1, 0, 1)):
        cy, cx = 32 + row * 64 - t // 2, 32 + col * 64 - t // 2 + ph + (row & 1)
        img[cy - 24 + 0: cy + 24, cx: cx + t] = 220      # vertical bar
        img[cy: cy + t, cx - 24: cx + 24] = 220          # horizontal bar
# a diagonal line and a soft disc in the last column for comparison
for i in range(40): img[200 + i // 2, 200 + i] = 30
yy, xx = np.mgrid[:N, :N]; disc = (yy - 230) ** 2 + (xx - 40) ** 2 < 15 ** 2; img[disc] = 180

LL, HL, LH, HH = dwt2(img)

def signed_rgb(b, vmax):
    a = np.log2(np.abs(b) + 1) / np.log2(vmax + 1); a = np.clip(a, 0, 1)
    r = np.where(b > 0, 255, 255 * (1 - a)); g = 255 * (1 - a); bl = np.where(b < 0, 255, 255 * (1 - a))
    return np.stack([r, g, bl], -1).astype(np.uint8)

vmax = max(int(np.abs(x).max()) for x in (HL, LH, HH)); S = 2
tiles = [('original', np.stack([img.clip(0, 255).astype(np.uint8)] * 3, -1)),
         ('LL', np.stack([LL.clip(0, 255).astype(np.uint8)] * 3, -1).repeat(S, 0).repeat(S, 1)),
         ('HL0 (vertical edges)', signed_rgb(HL, vmax).repeat(S, 0).repeat(S, 1)),
         ('LH0 (horizontal edges)', signed_rgb(LH, vmax).repeat(S, 0).repeat(S, 1)),
         ('HH0', signed_rgb(HH, vmax).repeat(S, 0).repeat(S, 1))]
pad, top = 12, 22; Wt = N + pad
out = Image.new('RGB', (pad + Wt * 3, pad + (N + top + pad) * 2), 'white'); dr = ImageDraw.Draw(out)
for i, (name, a) in enumerate(tiles):
    x, y = pad + (i % 3) * Wt, pad + (i // 3) * (N + top + pad)
    dr.text((x, y), name, fill='black'); out.paste(Image.fromarray(a), (x, y + top))
dr.text((pad + 2 * Wt, pad + N + top + pad), 'thickness by row: 1, 2, 3, 6 px\ncolumns: even / odd phase\n+ red, - blue, lg2 scale, max |%d|' % vmax, fill='black')
out.save(sys.argv[1])
for n, b in (('HL', HL), ('LH', LH), ('HH', HH)): print(n, 'nonzero %.1f%%' % (100 * (b != 0).mean()), 'max', int(np.abs(b).max()))

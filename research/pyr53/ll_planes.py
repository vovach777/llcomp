# The coarsest LL band itself ("thumbnail left after the pyramid"), per plane, as 8-bit with clipping:
# Y clipped to 0..255, U = B-G and V = R-G shifted by +128 then clipped. Contact sheet + one PGM per plane.
# usage: python3 ll_planes.py MINS dir_with_bins out.png [scale] [pgm_dir]
import sys, glob, os, numpy as np
from PIL import Image, ImageDraw
from ll_stop import levels, bands
mins, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
S = int(sys.argv[4]) if len(sys.argv) > 4 else 4; pgm = sys.argv[5] if len(sys.argv) > 5 else None
if pgm: os.makedirs(pgm, exist_ok=True)
rows = []; agg = np.zeros((3, 2))
for fn in sorted(glob.glob(src + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W)
    lw, lh = levels(W, H, mins); name = os.path.basename(fn)[:-4]; tiles = []; st = []
    for p in range(3):
        B, L = bands(pl[p], W, lw, lh); v = B[(L + 1, 0)].astype(np.int64) + (0 if p == 0 else 128)
        c = (v < 0) | (v > 255); st.append((int(v.min()), int(v.max()), 100 * c.mean())); agg[p] += (c.sum(), c.size)
        g = np.clip(v, 0, 255).astype(np.uint8)
        if pgm: Image.fromarray(g).save(os.path.join(pgm, '%s_LL%d_%s.pgm' % (name, L, 'YUV'[p])))
        tiles.append(Image.fromarray(g).convert('RGB').resize((g.shape[1] * S, g.shape[0] * S), Image.NEAREST))
    rows.append((name, L, lw[L], lh[L], tiles, st))
pad, th = 6, 16
cw = max(sum(t.width for t in r[4]) + pad * 4 for r in rows); ch = sum(r[4][0].height + th + pad for r in rows) + th
sheet = Image.new('RGB', (cw, ch), (32, 32, 32)); d = ImageDraw.Draw(sheet)
d.text((pad, 2), 'LL planes Y | U+128 | V+128, clip 0..255, x%d' % S, fill=(230, 230, 230)); y = th
for name, L, w, h, tiles, st in rows:
    d.text((pad, y + 2), '%s L=%d %dx%d  Y %d..%d (%.2f%%)  U %d..%d (%.2f%%)  V %d..%d (%.2f%%) clipped' % ((name, L, w, h) + sum(st, ())), fill=(230, 230, 230))
    x = pad
    for t in tiles: sheet.paste(t, (x, y + th)); x += t.width + pad
    y += th + tiles[0].height + pad
sheet.save(out)
print(out, sheet.size, 'clipped Y/U/V %%: %.3f %.3f %.3f' % tuple(100 * agg[:, 0] / agg[:, 1]))
for r in rows: print(r[0], r[5])

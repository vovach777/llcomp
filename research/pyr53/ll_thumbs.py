# Contact sheet of the coarsest LL ("thumbnails") and their MED residuals, 8-bit with clipping.
# Per image: LL back to RGB by the inverse RCT (5/3 keeps DC gain 1, so LL is in pixel scale), then MED residual
# of Y, U, V shown as 128 + e. Everything clipped to 0..255, nearest-neighbour upscale.
# usage: python3 ll_thumbs.py MINS dir_with_bins out.png [scale]
import sys, glob, os, numpy as np
from PIL import Image, ImageDraw
from ll_stop import levels, bands

def med_res(v):
    v = v.astype(np.int64); P = np.pad(v, ((1, 0), (1, 1)), mode='edge')
    a = P[1:, :-2].copy(); b = P[:-1, 1:-1]; c = P[:-1, :-2]; a[:, 0] = b[:, 0]
    mx = np.maximum(a, b); mn = np.minimum(a, b)
    return v - np.where(c >= mx, mn, np.where(c <= mn, mx, a + b - c))

mins, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]; S = int(sys.argv[4]) if len(sys.argv) > 4 else 4
rows = []
for fn in sorted(glob.glob(src + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W)
    lw, lh = levels(W, H, mins); ll = []
    for p in range(3): B, L = bands(pl[p], W, lw, lh); ll.append(B[(L + 1, 0)].astype(np.int64))
    Y, U, V = ll; G = Y - ((U + V) >> 2); R = V + G; Bc = U + G
    rgb = np.clip(np.stack([R, G, Bc], -1), 0, 255).astype(np.uint8)
    tiles = [Image.fromarray(rgb)]
    st = []
    for p in ll:
        e = med_res(p); st.append((np.abs(e).mean(), (np.abs(e) > 127).mean()))
        tiles.append(Image.fromarray(np.clip(128 + e, 0, 255).astype(np.uint8)).convert('RGB'))
    tiles = [t.resize((t.width * S, t.height * S), Image.NEAREST) for t in tiles]
    name = os.path.basename(fn)[:-4]
    rows.append((name, tiles, (L, lw[L], lh[L]), st))
pad, th = 6, 16
cw = max(sum(t.width for t in r[1]) + pad * 5 for r in rows); ch = sum(max(t.height for t in r[1]) + th + pad for r in rows) + th
sheet = Image.new('RGB', (cw, ch), (32, 32, 32)); d = ImageDraw.Draw(sheet)
d.text((pad, 2), 'LL (RGB)   |   MED residual Y   |   U   |   V    (128+e, clip 0..255, x%d)' % S, fill=(230, 230, 230))
y = th
for name, tiles, (L, w, h), st in rows:
    d.text((pad, y + 2), '%s  L=%d  LL %dx%d  mean|e| Y %.1f U %.1f V %.1f  clipped %.1f/%.1f/%.1f%%' % (name, L, w, h, st[0][0], st[1][0], st[2][0], 100 * st[0][1], 100 * st[1][1], 100 * st[2][1]), fill=(230, 230, 230))
    x = pad
    for t in tiles: sheet.paste(t, (x, y + th)); x += t.width + pad
    y += th + max(t.height for t in tiles) + pad
sheet.save(out); print(out, sheet.size)

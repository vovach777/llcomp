# The coarsest LL band back in colour (inverse RCT; 5/3 keeps DC gain 1), 8-bit clipped, grid sheet.
# usage: python3 ll_rgb.py MINS dir_with_bins out.png [scale] [cols] [png_dir]
import sys, glob, os, numpy as np
from PIL import Image, ImageDraw
from ll_stop import levels, bands
mins, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
S = int(sys.argv[4]) if len(sys.argv) > 4 else 6; C = int(sys.argv[5]) if len(sys.argv) > 5 else 3
pdir = sys.argv[6] if len(sys.argv) > 6 else None
if pdir: os.makedirs(pdir, exist_ok=True)
items = []
for fn in sorted(glob.glob(src + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H, mins)
    ll = [bands(pl[p], W, lw, lh)[0][(len(lw), 0)].astype(np.int64) for p in range(3)]
    Y, U, V = ll; G = Y - ((U + V) >> 2); R = V + G; B = U + G
    rgb = np.stack([R, G, B], -1); clip = 100 * ((rgb < 0) | (rgb > 255)).any(-1).mean()
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)); name = os.path.basename(fn)[:-4]
    if pdir: im.save(os.path.join(pdir, name + '_LL.png'))
    items.append((name, im.resize((im.width * S, im.height * S), Image.NEAREST), im.size, clip))
pad, th = 8, 16
cw = max(i[1].width for i in items) + pad; rh = max(i[1].height for i in items) + th + pad
rows = (len(items) + C - 1) // C
sheet = Image.new('RGB', (C * cw + pad, rows * rh + pad), (32, 32, 32)); d = ImageDraw.Draw(sheet)
for k, (name, im, (w, h), clip) in enumerate(items):
    x = pad + (k % C) * cw; y = pad + (k // C) * rh
    d.text((x, y), '%s  %dx%d  clip %.1f%%' % (name, w, h, clip), fill=(230, 230, 230)); sheet.paste(im, (x, y + th))
sheet.save(out); print(out, sheet.size)

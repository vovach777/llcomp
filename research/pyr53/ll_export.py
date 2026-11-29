# Export the coarsest LL band of pyr53 (XDUMP of pyr53_fse4x, same MINS) as files for other coders:
#   text header "LL-LE-P\n<w> <h>\n", then planes Y, U, V (planar), each w*h values, u16 little endian
#   = the int16 value in two's complement (Y and the chroma go negative), row-major.
# usage: python3 ll_export.py MINS dir_with_bins out_dir   -> out_dir/<name>.ll, prints ranges
import sys, glob, os, numpy as np
from ll_stop import levels, bands
mins, src, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
lo = [1 << 30] * 3; hi = [-(1 << 30)] * 3; n = 0
for fn in sorted(glob.glob(src + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W)
    lw, lh = levels(W, H, mins)
    ll = []
    for p in range(3):
        B, L = bands(pl[p], W, lw, lh); v = B[(L + 1, 0)]
        assert v.min() >= -32768 and v.max() <= 32767
        lo[p] = min(lo[p], int(v.min())); hi[p] = max(hi[p], int(v.max())); ll.append(v.astype('<i2'))
    h, w = ll[0].shape
    with open(os.path.join(out, os.path.basename(fn)[:-4] + '.ll'), 'wb') as f:
        f.write(b'LL-LE-P\n%d %d\n' % (w, h))
        for v in ll: f.write(v.view('<u2').tobytes())
    n += 1
print(n, 'files; ranges Y %d..%d U %d..%d V %d..%d' % (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))

# LL 128 thumbnail: share of exact zeros (and |e| <= 1) among MED residuals vs the full 5/3 of the thumbnail
# (all detail coefficients + MED residual of the last LL), per plane and per 5/3 level.
# usage: python3 thumb_zeros.py dir_xd128
import sys, glob, numpy as np
from ll_stop import levels, bands
from thumb_med_vs_pyr import decompose, med_res
A = {}; Lv = {}
def add(key, e):
    r = A.setdefault(key, [0, 0, 0]); e = np.abs(e).ravel(); r[0] += e.size; r[1] += (e == 0).sum(); r[2] += (e <= 1).sum()
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H, 128); L = len(lw) - 1
    for p in range(3):
        pn = 'Y' if p == 0 else 'UV'; ll = bands(pl[p], W, lw, lh)[0][(L + 1, 0)]
        m = med_res(ll); add(('MED', pn), m); add(('MED', 'all'), m)
        top, det = decompose(ll)
        for k, t in enumerate(det, 1):
            for a in t:
                if a.size: add(('5/3', pn), a); add(('5/3', 'all'), a); add(('lev%d' % k, 'all'), a)
        r = med_res(top) if top.size > 1 else top; add(('5/3', pn), r); add(('5/3', 'all'), r); add(('LLend', 'all'), r)
for k, (n, z, z1) in A.items(): print('%-6s %-3s n=%7d  zeros %5.1f%%  |e|<=1 %5.1f%%' % (k[0], k[1], n, 100 * z / n, 100 * z1 / n))

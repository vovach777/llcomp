# LL 128 thumbnail: on every level both 5/3 and Haar decompose THE SAME input (the low band left by the better one),
# the cheaper is kept and the walk goes deeper from it. Per-level bytes of both, per image or summed.
# Ideal order-0 entropy, one table per subband per plane, no headers.
# usage: python3 thumb_greedy_levels.py dir_xd128 [image names...]
import sys, glob, os, numpy as np
from ll_stop import levels, bands
from thumb_med_vs_pyr import H0, zz, lift1d
from thumb_53_vs_haar import haar
def step(cur, f):
    L, Hh = f(cur); LL, LH = f(L.T); HL, HH = f(Hh.T)
    return LL.T, sum(H0(zz(a).ravel()) for a in (HL, LH, HH) if a.size)
def full(v, f):
    cur = v.astype(np.int64); t = 0.0
    while min(cur.shape) > 1: cur, b = step(cur, f); t += b
    return t + cur.size * 16
files = sorted(glob.glob(sys.argv[1] + '/*.bin'))
if len(sys.argv) > 2: files = [os.path.join(sys.argv[1], n + '.bin') for n in sys.argv[2:]]
S = {}; tf = {'5': 0.0, 'h': 0.0, 'g': 0.0}
for fn in files:
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H, 128); L = len(lw) - 1
    for p in range(3):
        ll = bands(pl[p], W, lw, lh)[0][(L + 1, 0)].astype(np.int64)
        tf['5'] += full(ll, lift1d); tf['h'] += full(ll, haar)
        cur = ll; l = 0; g = 0.0
        while min(cur.shape) > 1:
            l += 1; sh = cur.shape; a, ba = step(cur, lift1d); h, bh = step(cur, haar)
            r = S.setdefault(l, [0.0, 0.0, sh, 0]); r[0] += ba; r[1] += bh; r[3] += bh < ba
            g += min(ba, bh); cur = h if bh < ba else a
        tf['g'] += g + cur.size * 16
print('| уровень | вход | 5/3, байт | Haar, байт | Haar к 5/3 | Haar выбран (плоскостей) |'); print('|---|---|---|---|---|---|')
for l, (a, h, sh, n) in sorted(S.items()):
    if a == 0 and h == 0: continue
    print('| %d | %d×%d | %.0f | %.0f | %+.1f%% | %d из %d |' % (l, sh[1], sh[0], a / 8, h / 8, 100 * (h / a - 1), n, 3 * len(files)))
print('пирамиды целиком: 5/3 %.0f · лучший на уровень %.0f (%+.2f%%) · Haar %.0f (%+.2f%%)' % (tf['5'] / 8, tf['g'] / 8, 100 * (tf['g'] / tf['5'] - 1), tf['h'] / 8, 100 * (tf['h'] / tf['5'] - 1)))

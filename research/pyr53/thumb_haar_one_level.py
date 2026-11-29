# LL 128 thumbnail: all levels by 5/3, only level k by Haar; total bytes vs full 5/3 (same input everywhere).
# Ideal order-0 entropy, one table per subband per plane, last 1-pixel LL as 16 raw bits.
# usage: python3 thumb_haar_one_level.py dir_xd128 [MINS=128]
import sys, glob, numpy as np
from ll_stop import levels, bands
from thumb_med_vs_pyr import H0, zz, lift1d
from thumb_53_vs_haar import haar
MINS = int(sys.argv[2]) if len(sys.argv) > 2 else 128
def run(v, hk):  # hk = level done by Haar (1 = finest), 0 = none; returns (total bits, bits of that level)
    cur = v.astype(np.int64); tot = 0.0; l = 0; lv = {}
    while min(cur.shape) > 1:
        l += 1; f = haar if l == hk else lift1d
        L, Hh = f(cur); LL, LH = f(L.T); HL, HH = f(Hh.T); cur = LL.T
        b = sum(H0(zz(a).ravel()) for a in (HL, LH, HH) if a.size); lv[l] = b; tot += b
    return tot + cur.size * 16, lv
ths = []
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H, MINS); L = len(lw) - 1
    ths += [bands(pl[p], W, lw, lh)[0][(L + 1, 0)] for p in range(3)]
base = 0.0; blev = {}
for t in ths:
    b, lv = run(t, 0); base += b
    for k, v in lv.items(): blev[k] = blev.get(k, 0) + v
print('| уровень на Haar (1 = мелкий) | этот уровень: 5/3 → Haar | вся миниатюра | к полному 5/3 |'); print('|---|---|---|---|')
print('| нет (всё 5/3) | — | %.0f | 0 |' % (base / 8))
for k in range(1, 8):
    tot = 0.0; lk = 0.0
    for t in ths: b, lv = run(t, k); tot += b; lk += lv.get(k, 0)
    if k in blev: print('| %d | %.0f → %.0f | %.0f | %+.2f%% (%+.0f байт) |' % (k, blev[k] / 8, lk / 8, tot / 8, 100 * (tot / base - 1), (tot - base) / 8))

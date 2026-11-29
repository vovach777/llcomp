# LL 128 thumbnail, full decomposition only: 5/3 with update vs the same lifting without update.
# Ideal order-0 entropy, one table per subband per plane, no headers; the last 1-pixel LL as 16 raw bits.
# usage: python3 thumb_upd_vs_noupd.py dir_xd128
import sys, glob, numpy as np
from ll_stop import levels, bands
from thumb_med_vs_pyr import H0, zz, lift1d
from thumb_noupdate import lift1d_p
def bands_bits(v, lift):
    cur = v.astype(np.int64); lev = []
    while min(cur.shape) > 1:
        L, Hh = lift(cur); LL, LH = lift(L.T); HL, HH = lift(Hh.T); cur = LL.T
        lev.append(sum(H0(zz(a).ravel()) for a in (HL, LH, HH) if a.size))
    return lev, cur.size * 16
T = {'u': [0] * 8, 'p': [0] * 8}; tot = {'u': 0, 'p': 0}; rows = []
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    name = fn.split('/')[-1][:-4]
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H, 128); L = len(lw) - 1
    r = {'u': 0, 'p': 0}
    for p in range(3):
        ll = bands(pl[p], W, lw, lh)[0][(L + 1, 0)]
        for k, f in (('u', lift1d), ('p', lift1d_p)):
            lev, last = bands_bits(ll, f); r[k] += sum(lev) + last
            for i, b in enumerate(lev): T[k][i] += b
            T[k][7] += last
    rows.append((name, r)); tot['u'] += r['u']; tot['p'] += r['p']
print('| картинка | 5/3, байт | без update, байт | разница |'); print('|---|---|---|---|')
for n, r in rows: print('| %s | %.0f | %.0f | %+.1f%% |' % (n, r['u'] / 8, r['p'] / 8, 100 * (r['p'] / r['u'] - 1)))
print('| **всего** | **%.0f** | **%.0f** | **%+.2f%%** |' % (tot['u'] / 8, tot['p'] / 8, 100 * (tot['p'] / tot['u'] - 1)))
print(); print('| уровень (1 = мелкий) | 5/3, байт | без update, байт | разница |'); print('|---|---|---|---|')
for i in range(7):
    if T['u'][i]: print('| %d | %.0f | %.0f | %+.1f%% |' % (i + 1, T['u'][i] / 8, T['p'][i] / 8, 100 * (T['p'][i] / T['u'][i] - 1)))

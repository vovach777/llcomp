# LL 128 thumbnail, full decomposition: 5/3 vs integer Haar (S-transform: d = odd - even, s = even + (d >> 1);
# odd length: the last even sample passes to the low band). Ideal order-0 entropy, one table per subband per plane,
# no headers; the last 1-pixel LL as 16 raw bits. Haar is checked to be invertible.
# usage: python3 thumb_53_vs_haar.py dir_xdM [M=128]  (M = MINS the dump was made with)
import sys, glob, numpy as np
from ll_stop import levels, bands
from thumb_med_vs_pyr import H0, zz, lift1d
MINS = int(sys.argv[2]) if len(sys.argv) > 2 else 128

def haar(x):
    n = x.shape[-1]
    if n < 2: return x.copy(), x[..., :0].copy()
    E = x[..., 0::2].astype(np.int64); O = x[..., 1::2].astype(np.int64); no = O.shape[-1]
    d = O - E[..., :no]; s = E.copy(); s[..., :no] = E[..., :no] + (d >> 1)
    return s, d
def ihaar(s, d):
    no = d.shape[-1]; E = s.copy(); E[..., :no] = s[..., :no] - (d >> 1); O = d + E[..., :no]
    x = np.empty(s.shape[:-1] + (s.shape[-1] + no,), np.int64); x[..., 0::2] = E; x[..., 1::2] = O; return x

def bits(v, lift):
    cur = v.astype(np.int64); lev = []
    while min(cur.shape) > 1:
        L, Hh = lift(cur); LL, LH = lift(L.T); HL, HH = lift(Hh.T); cur = LL.T
        lev.append(sum(H0(zz(a).ravel()) for a in (HL, LH, HH) if a.size))
    return lev, cur.size * 16

# hybrid: 5/3 for the first k levels, Haar below
def bits_mix(v, k):
    cur = v.astype(np.int64); tot = 0.0; l = 0
    while min(cur.shape) > 1:
        f = lift1d if l < k else haar
        L, Hh = f(cur); LL, LH = f(L.T); HL, HH = f(Hh.T); cur = LL.T; l += 1
        tot += sum(H0(zz(a).ravel()) for a in (HL, LH, HH) if a.size)
    return tot + cur.size * 16
if __name__ == '__main__':
    T = {'5/3': [0] * 8, 'haar': [0] * 8}; tot = {'5/3': 0, 'haar': 0}; rows = []
    for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
        name = fn.split('/')[-1][:-4]
        hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
        pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H, MINS); L = len(lw) - 1
        r = {'5/3': 0, 'haar': 0}
        for p in range(3):
            ll = bands(pl[p], W, lw, lh)[0][(L + 1, 0)].astype(np.int64)
            s, d = haar(ll); assert np.array_equal(ihaar(s, d), ll)
            for k, f in (('5/3', lift1d), ('haar', haar)):
                lev, last = bits(ll, f); r[k] += sum(lev) + last
                for i, b in enumerate(lev): T[k][i] += b
        rows.append((name, r)); tot['5/3'] += r['5/3']; tot['haar'] += r['haar']
    print('| картинка | 5/3, байт | Haar, байт | Haar к 5/3 |'); print('|---|---|---|---|')
    for n, r in rows: print('| %s | %.0f | %.0f | %+.1f%% |' % (n, r['5/3'] / 8, r['haar'] / 8, 100 * (r['haar'] / r['5/3'] - 1)))
    print('| **всего** | **%.0f** | **%.0f** | **%+.2f%%** |' % (tot['5/3'] / 8, tot['haar'] / 8, 100 * (tot['haar'] / tot['5/3'] - 1)))
    print(); print('| уровень (1 = мелкий) | 5/3, байт | Haar, байт | Haar к 5/3 |'); print('|---|---|---|---|')
    for i in range(7):
        if T['5/3'][i]: print('| %d | %.0f | %.0f | %+.1f%% |' % (i + 1, T['5/3'][i] / 8, T['haar'][i] / 8, 100 * (T['haar'][i] / T['5/3'][i] - 1)))

    print(); print('| 5/3 на первых k уровнях, дальше Haar | байт | к 5/3 полному |'); print('|---|---|---|')
    for k in range(0, 5):
        t = 0.0
        for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
            hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
            pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H, MINS); L = len(lw) - 1
            for p in range(3): t += bits_mix(bands(pl[p], W, lw, lh)[0][(L + 1, 0)], k)
        print('| k = %d | %.0f | %+.2f%% |' % (k, t / 8, 100 * (t / tot['5/3'] - 1)))

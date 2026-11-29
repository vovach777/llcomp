# LL 128 thumbnail: full 5/3 vs the same lifting WITHOUT the update step (low band = even samples, high band =
# odd minus (left+right)>>1; a predict-only pyramid). Ideal order-0 entropy, one table per subband per plane, last LL
# by MED, no headers; entropy per depth; value range of the low bands.
# usage: python3 thumb_noupdate.py dir_xd128
import sys, glob, numpy as np
from ll_stop import levels, bands
from thumb_med_vs_pyr import H0, zz, med_res, lift1d

def lift1d_p(x):  # predict only
    n = x.shape[-1]
    if n < 2: return x.copy(), x[..., :0].copy()
    E = x[..., 0::2].astype(np.int64); O = x[..., 1::2].astype(np.int64); no = O.shape[-1]
    Eb = np.concatenate([E[..., 1:], E[..., -1:]], -1)[..., :no]
    return E, O - ((E[..., :no] + Eb) >> 1)

def depth_curve(v, lift):
    cur = v.astype(np.int64); acc = 0.0; out = [H0(zz(med_res(cur)).ravel())]; lo, hi = cur.min(), cur.max()
    while min(cur.shape) > 1:
        L, Hh = lift(cur); LL, LH = lift(L.T); HL, HH = lift(Hh.T); cur = LL.T
        acc += sum(H0(zz(a).ravel()) for a in (HL, LH, HH) if a.size)
        out.append(acc + (H0(zz(med_res(cur)).ravel()) if cur.size > 1 else 16)); lo, hi = min(lo, cur.min()), max(hi, cur.max())
    return out, lo, hi

if __name__ == '__main__':
    S = {'5/3': [], 'no update': []}; per = []; rng = {}
    for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
        name = fn.split('/')[-1][:-4]
        hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
        pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H, 128); L = len(lw) - 1
        row = {}
        for p in range(3):
            ll = bands(pl[p], W, lw, lh)[0][(L + 1, 0)]
            for k, f in (('5/3', lift1d), ('no update', lift1d_p)):
                c, lo, hi = depth_curve(ll, f); S[k].append(c); row[k] = row.get(k, 0) + c[-1]; row['med'] = row.get('med', 0) + (c[0] if k == '5/3' else 0)
                r = rng.setdefault((k, 'YUV'[p]), [1e9, -1e9]); r[0] = min(r[0], lo); r[1] = max(r[1], hi)
        per.append((name, row))
    def total(curves, d): return sum(c[min(d, len(c) - 1)] for c in curves)
    m = total(S['5/3'], 0)
    print('| уровней | 5/3 | без update |'); print('|---|---|---|')
    for d in range(0, 8):
        a, b = total(S['5/3'], d), total(S['no update'], d)
        print('| %d | %.0f (%+.2f%%) | %.0f (%+.2f%%) |' % (d, a / 8, 100 * (a / m - 1), b / 8, 100 * (b / m - 1)))
    print()
    print('| картинка | MED | 5/3 полное | без update полное |'); print('|---|---|---|---|')
    for name, r in per: print('| %s | %.0f | %+.1f%% | %+.1f%% |' % (name, r['med'] / 8, 100 * (r['5/3'] / r['med'] - 1), 100 * (r['no update'] / r['med'] - 1)))
    print()
    for (k, p), (lo, hi) in sorted(rng.items()): print('диапазон низких полос %-9s %s: %d..%d' % (k, p, lo, hi))

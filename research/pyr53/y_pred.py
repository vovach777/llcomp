# Cross-plane prediction of chroma detail coefficients from Y at the same position (Y is decoded first):
# residual U' = U - round(a * Y), a per band from a small signalled set; order-0 entropy vs plain U (one table per band).
# Also V from Y and V from (Y, U). All detail levels, 12 images.
import sys, glob, numpy as np
exec(open(__file__.replace('y_pred.py', 'rice_parent.py')).read().split('R = {}')[0])
A = np.arange(-16, 17) / 16.0
def best(z0, ref):
    bh = H0(zz(z0)); ba = 0.0
    for a in A:
        if a == 0: continue
        h = H0(zz(z0 - np.round(a * ref).astype(np.int64)))
        if h < bh: bh, ba = h, a
    return bh, ba
tot = {}; corr = {}
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H)
    B = [bands(pl[p], W, lw, lh)[0] for p in range(3)]
    for (lev, b) in B[0]:
        if b == 0: continue
        y = B[0][(lev, b)].astype(np.int64).ravel(); u = B[1][(lev, b)].astype(np.int64).ravel(); v = B[2][(lev, b)].astype(np.int64).ravel()
        k = 'l1' if lev == 1 else ('l2' if lev == 2 else 'l3+')
        for name, z, ref in (('U from Y', u, y), ('V from Y', v, y), ('V from U', v, u)):
            h0 = H0(zz(z)); hb, a = best(z, ref)
            t = tot.setdefault((name, k), [0.0, 0.0]); t[0] += h0; t[1] += hb
            if y.std() > 0 and z.std() > 0: corr.setdefault((name, k), []).append(np.corrcoef(z, ref)[0, 1])
print('order-0 entropy of chroma details after predicting from another plane (best a per band), vs no prediction')
for name in ('U from Y', 'V from Y', 'V from U'):
    for k in ('l1', 'l2', 'l3+'):
        t = tot[(name, k)]; print('  %-9s %-4s  corr %+.2f   %+6.2f%%' % (name, k, np.median(corr[(name, k)]), 100 * (t[1] / t[0] - 1)))
    t0 = sum(tot[(name, k)][0] for k in ('l1', 'l2', 'l3+')); t1 = sum(tot[(name, k)][1] for k in ('l1', 'l2', 'l3+'))
    print('  %-9s all   %+6.2f%%' % (name, 100 * (t1 / t0 - 1)))

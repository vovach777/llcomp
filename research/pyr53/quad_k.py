# Vladimir's idea: quad alphabet with k inside.  Per quad (2x2 children of one parent) the quad class c (Argon's
# QUADCTX: ParCache m smoothed by a 3x3 cross, 10 half-octaves) picks k[c]; each child gives q = z >> k clipped to
# 0..E-1 or ESC; the quad symbol = (q1..q4) in base E+1 (E = 3 -> 256 symbols, E = 4 -> 625); low k bits of every
# child raw; an escaped child codes (z >> k) - E with its own order-0 table per class.  k[c] per (band, class) is the
# best of 0..9.  Order-0 entropy per (plane, band, class) table, levels 1-2, against one table per band.
# usage: python3 quad_k.py dir_with_xdump_bins
import sys, glob, numpy as np
src = open(__file__.rsplit('/', 1)[0] + '/quad_joint.py').read()
exec(src.split("tot = {")[0])

from scipy.special import gammaln
KT = len(sys.argv) > 2 and sys.argv[2] == 'kt'
def H(x, A=1024):   # order-0 cost; with 'kt' the adaptive Krichevsky-Trofimov cost (pays for learning the table)
    _, c = np.unique(x, return_counts=True); n = c.sum()
    if not KT: return float(-(c * np.log2(c / n)).sum())
    return float((gammaln(n + A / 2) - gammaln(A / 2) - (gammaln(c + 0.5) - gammaln(0.5)).sum()) / np.log(2))

def quad_cost(Z, E, k):   # Z: (nq, 4) zigzag values of one class
    q = Z >> k; esc = q >= E; s = np.where(esc, E, q)
    S = ((s[:, 0] * (E + 1) + s[:, 1]) * (E + 1) + s[:, 2]) * (E + 1) + s[:, 3]
    r = (q - E)[esc]
    return H(S, (E + 1) ** 4) + 4 * k * len(Z) + (H(r) if r.size else 0.0), len(Z) + int(esc.sum())

R = {'per child, full FSE': 0.0, 'quad E=3 (256), k inside': 0.0, 'quad E=4 (625), k inside': 0.0,
     'quad E=3, k=0 (no k)': 0.0, 'quad E=4, k=0 (no k)': 0.0}
syms = dict.fromkeys(R, 0); base = 0.0; ncoef = 0; ks = []
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, Hh = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, Hh, W); lw, lh = levels(W, Hh)
    for p in range(3):
        B, L = bands(pl[p], W, lw, lh)
        for lev in (1, 2):
            if lev >= L: continue
            par = [B[(lev + 1, o)] for o in (1, 2, 3)]; ph = max(a.shape[0] for a in par); pw = max(a.shape[1] for a in par)
            A = [np.minimum(np.abs(pad(a, ph, pw)), 2047) for a in par]
            for o in range(3):
                v = B[(lev, o + 1)]; h, w = (v.shape[0] // 2) * 2, (v.shape[1] // 2) * 2
                if h < 2 or w < 2: continue
                z = zz(v[:h, :w]).astype(np.int64)
                o1, o2 = [i for i in range(3) if i != o]; m = (2 * A[o] + A[o1] + A[o2] + 2) >> 2
                mp = np.pad(m, 1, mode='edge'); ms = (4 * m + mp[:-2, 1:-1] + mp[2:, 1:-1] + mp[1:-1, :-2] + mp[1:-1, 2:] + 4) >> 3
                qy = np.minimum(np.arange(h // 2), ph - 1); qx = np.minimum(np.arange(w // 2), pw - 1)
                kq = cls_of(ms[np.ix_(qy, qx)]).ravel()
                Z = np.stack([z[0::2, 0::2].ravel(), z[0::2, 1::2].ravel(), z[1::2, 0::2].ravel(), z[1::2, 1::2].ravel()], 1)
                base += H(z.ravel()); ncoef += z.size
                for c in np.unique(kq):
                    Zc = Z[kq == c]
                    R['per child, full FSE'] += H(Zc.ravel()); syms['per child, full FSE'] += Zc.size
                    for E in (3, 4):
                        best = min((quad_cost(Zc, E, k) + (k,) for k in range(10)), key=lambda t: t[0])
                        R['quad E=%d (%d), k inside' % (E, (E + 1) ** 4)] += best[0]; syms['quad E=%d (%d), k inside' % (E, (E + 1) ** 4)] += best[1]
                        if E == 4: ks.append((int(c), best[2]))
                        b0 = quad_cost(Zc, E, 0); R['quad E=%d, k=0 (no k)' % E] += b0[0]; syms['quad E=%d, k=0 (no k)' % E] += b0[1]
print('variant                         vs one table/band   symbols per coef')
for n in R: print('%-32s %+7.2f%%            %.3f' % (n, 100 * (R[n] / base - 1), syms[n] / ncoef))
kk = np.array(ks); print('typical k per class (E=4, median over bands):', [int(np.median(kk[kk[:, 0] == c, 1])) for c in range(10) if (kk[:, 0] == c).any()])

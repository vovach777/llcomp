# Vladimir's idea: a context bit "the parent neighbours used by the 2x2 interpolation agree / disagree".
# Base = Argon's F3 class (ParCache: m = (2|P_own| + |P_o1| + |P_o2| + 2) >> 2 on the parent level, child takes
# pv = (2 m[c] + m[h] + m[v] + 2) >> 2 with h / v neighbours chosen toward the child's phase, 10 half-octaves).
# Extra bits (all causal: parent level is fully decoded before the children):
#   EQ    : half-octave class of m[c], m[h], m[v] all equal (flat) or not
#   EQ8   : the same with octaves (bit length)
#   EQHV  : two bits, h equal / v equal separately
#   DOM   : own orientation dominates the parent point (|P_own| >= max of the other two)
#   SGN   : sign parity of the three parents at the point (diagonal "/" vs "\")
# Order-0 entropy per (plane, band, class) table, all detail bands that have a parent; header cost not counted.
# usage: python3 quad_mask.py dir_with_xdump_bins
import sys, glob, numpy as np
exec(open(__file__.rsplit('/', 1)[0] + '/rice_parent.py').read().split('R = {}')[0])

def cls_of(a, nt=9):
    a = np.asarray(a, np.int64); b = bitlen(a)
    c = np.where(b == 2, a, 2 * b - 2 + ((a >> np.maximum(b - 2, 0)) & 1))
    c = np.where(a <= 1, (a > 0).astype(np.int64), c)
    return np.minimum(c, nt)

def pad(a, h, w):
    return np.pad(a, ((0, h - a.shape[0]), (0, w - a.shape[1])), mode='edge')

def Hctx(z, k):
    key = k * 4096 + z; _, c = np.unique(key, return_counts=True)
    # per-context entropy = sum over symbols n log(n_ctx / n)
    kk, kc = np.unique(k, return_counts=True); tot = dict(zip(kk.tolist(), kc.tolist()))
    u, c = np.unique(key, return_counts=True); ctx = u // 4096
    nctx = np.array([tot[int(x)] for x in ctx])
    return float(-(c * np.log2(c / nctx)).sum()), len(kk)

names = ['F3', 'F3+EQ', 'F3+EQ8', 'F3+EQHV', 'F3+DOM', 'F3+SGN', 'F3+EQ+SGN']
bits = dict.fromkeys(names, 0.0); ntab = dict.fromkeys(names, 0)
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W)
    lw, lh = levels(W, H)
    for p in range(3):
        B, L = bands(pl[p], W, lw, lh)
        for lev in range(1, L):
            par = [B[(lev + 1, o)] for o in (1, 2, 3)]
            ph = max(a.shape[0] for a in par); pw = max(a.shape[1] for a in par)
            P = [pad(a, ph, pw) for a in par]; A = [np.minimum(np.abs(a), 2047) for a in P]
            for o in range(3):
                v = B[(lev, o + 1)]; h, w = v.shape; z = zz(v).astype(np.int64)
                o1, o2 = [i for i in range(3) if i != o]
                m = (2 * A[o] + A[o1] + A[o2] + 2) >> 2
                ys = np.arange(h); xs = np.arange(w)
                py = np.minimum(ys >> 1, ph - 1); px = np.minimum(xs >> 1, pw - 1)
                pyn = np.clip(py + np.where(ys & 1, 1, -1), 0, ph - 1); pxn = np.clip(px + np.where(xs & 1, 1, -1), 0, pw - 1)
                mc = m[np.ix_(py, px)]; mh = m[np.ix_(py, pxn)]; mv = m[np.ix_(pyn, px)]
                pv = (2 * mc + mh + mv + 2) >> 2
                k = cls_of(pv)
                qc, qh, qv = cls_of(mc), cls_of(mh), cls_of(mv)
                eq = (qc == qh) & (qc == qv)
                eq8 = (bitlen(mc) == bitlen(mh)) & (bitlen(mc) == bitlen(mv))
                dom = (A[o] >= np.maximum(A[o1], A[o2]))[np.ix_(py, px)]
                s = (np.sign(P[0]) * np.sign(P[1]) * np.sign(P[2]) >= 0)[np.ix_(py, px)]
                ks = {'F3': k, 'F3+EQ': k * 2 + eq, 'F3+EQ8': k * 2 + eq8, 'F3+EQHV': k * 4 + (qc == qh) * 2 + (qc == qv),
                      'F3+DOM': k * 2 + dom, 'F3+SGN': k * 2 + s, 'F3+EQ+SGN': k * 4 + eq * 2 + s}
                for n in names:
                    b_, t_ = Hctx(z.ravel(), np.asarray(ks[n], np.int64).ravel()); bits[n] += b_; ntab[n] += t_
base = bits['F3']; F3_FILE = 32537481 * 8   # F3 CTXTL=11 on the 12 images, bytes of the real codec
print('variant      tables  detail bits vs F3   ~ of file')
for n in names:
    print('%-12s %6d     %+7.3f%%        %+6.3f%%' % (n, ntab[n], 100 * (bits[n] / base - 1), 100 * (bits[n] - base) / F3_FILE))

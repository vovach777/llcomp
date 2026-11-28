# Class from the own parent plus the other two orientations at the same position ("the vector"): known before the band
# is decoded, so all classes of a band can be computed first. Order-0 entropy with 6 classes (bit_length of activity),
# levels 1-2, % vs one table per band. Siblings: same level, decoded earlier (HL before LH before HH).
import sys, glob, numpy as np
exec(open(__file__.replace('cross_ctx.py', 'rice_parent.py')).read().split('R = {}')[0])   # levels, bands, zz, H0, bitlen
NC = 6
def up2(a, h, w): return a[np.ix_(np.minimum(np.arange(h) // 2, a.shape[0] - 1), np.minimum(np.arange(w) // 2, a.shape[1] - 1))]
def fit(a, h, w):   # same-level sibling, cropped / edge-padded to (h, w)
    out = np.zeros((h, w), a.dtype); hh, ww = min(h, a.shape[0]), min(w, a.shape[1]); out[:hh, :ww] = a[:hh, :ww]
    if hh < h: out[hh:, :] = out[hh - 1:hh, :]
    if ww < w: out[:, ww:] = out[:, ww - 1:ww]
    return out
def Hcls(z, a): cls = np.minimum(bitlen(a), NC - 1); return sum(H0(z[cls == c]) for c in np.unique(cls))
V = {}; one = 0.0
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H)
    for p in range(3):
        B, L = bands(pl[p], W, lw, lh)
        for lev in (1, 2):
            for b in (1, 2, 3):
                v = B[(lev, b)]; z = zz(v).astype(np.int64); h, w = z.shape; a = np.abs(v).astype(np.int64)
                P = {o: up2(np.abs(B[(lev + 1, o)]).astype(np.int64), h, w) for o in (1, 2, 3)}
                own = P[b]; oth = [P[o] for o in (1, 2, 3) if o != b]
                sib = [fit(np.abs(B[(lev, o)]).astype(np.int64), h, w) for o in (1, 2, 3) if o < b]   # decoded before this band
                up = np.zeros_like(a); up[1:] = a[:-1]; ul = np.zeros_like(a); ul[1:, 1:] = a[:-1, :-1]; ur = np.zeros_like(a); ur[1:, :-1] = a[:-1, 1:]
                one += H0(z)
                cand = {
                    'own parent': own,
                    'own 4 + others 1+1': (4 * own + oth[0] + oth[1] + 3) // 6,
                    'own 2 + others 1+1': (2 * own + oth[0] + oth[1] + 2) // 4,
                    'max(own, others/2)': np.maximum(own, (oth[0] + oth[1]) // 2),
                    'own 4 + others 1+1 + siblings 2': (4 * own + oth[0] + oth[1] + 2 * sum(sib) + 3 + 2 * len(sib)) // (6 + 2 * len(sib)),
                    'parent + row above (current)': (4 * own + 2 * up + ul + ur + 4) // 8,
                }
                for k, act in cand.items(): V[k] = V.get(k, 0.0) + Hcls(z, act)
print('levels 1-2, 12 images, 6 classes; order-0 entropy vs one table per band (no headers)')
for k, x in V.items(): print('  %-34s %+6.2f%%' % (k, 100 * (x / one - 1)))

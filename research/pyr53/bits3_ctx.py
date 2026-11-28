# Vladimir's 3-bit context. "Gradient" = |P| <= 1 (the wavelet ate the slope, -1 0 1 is its noise; the coder handles
# a 3-value alphabet cheaply), "contour" = |P| >= T. Bit 0 = own parent contour (|P| >= Tc), bits 1-2 = the other two
# orientations' parents at the same position contour (|P| >= Tg). 8 classes per band. Tc = Tg = 2 is the plain split.
# Variant S: for LH / HH the already decoded siblings of the same level replace the other parents where they exist.
# Order-0 entropy, levels 1-2, 12 images, % vs one table per band; thresholds swept.
import sys, glob, numpy as np
exec(open(__file__.replace('bits3_ctx.py', 'rice_parent.py')).read().split('R = {}')[0])
def up2(a, h, w): return a[np.ix_(np.minimum(np.arange(h) // 2, a.shape[0] - 1), np.minimum(np.arange(w) // 2, a.shape[1] - 1))]
def fit(a, h, w):
    out = np.zeros((h, w), a.dtype); hh, ww = min(h, a.shape[0]), min(w, a.shape[1]); out[:hh, :ww] = a[:hh, :ww]
    if hh < h: out[hh:, :] = out[hh - 1:hh, :]
    if ww < w: out[:, ww:] = out[:, ww - 1:ww]
    return out
def Hk(key, nk):   # sum over classes of order-0 entropy; key = class * 4096 + symbol
    c = np.bincount(key, minlength=nk * 4096).reshape(nk, 4096).astype(np.float64); n = c.sum(1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'): t = np.where(c > 0, c * np.log2(np.where(n > 0, c / n, 1)), 0)
    return float(-t.sum())
TC = (2, 3, 4, 6, 8); TG = (2, 3, 4)
acc = {}; one = 0.0; act6 = 0.0
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H)
    for p in range(3):
        B, L = bands(pl[p], W, lw, lh)
        for lev in (1, 2):
            for b in (1, 2, 3):
                v = B[(lev, b)]; z = np.minimum(zz(v).astype(np.int64), 4095).ravel(); h, w = v.shape
                P = {o: up2(np.abs(B[(lev + 1, o)]).astype(np.int64), h, w).ravel() for o in (1, 2, 3)}
                own = P[b]; oth = [P[o] for o in (1, 2, 3) if o != b]
                sibs = {o: fit(np.abs(B[(lev, o)]).astype(np.int64), h, w).ravel() for o in (1, 2, 3) if o < b}
                othS = [sibs.get(o, P[o]) for o in (1, 2, 3) if o != b]
                one += Hk(z, 1)
                for tc in TC:
                    b0 = (own >= tc).astype(np.int64)
                    for tg in TG:
                        for name, o2 in (('parents', oth), ('siblings', othS)):
                            cls = b0 + 2 * (o2[0] >= tg) + 4 * (o2[1] >= tg)
                            k = (name, tc, tg); acc[k] = acc.get(k, 0.0) + Hk(cls * 4096 + z, 8)
res = sorted((100 * (x / one - 1), k) for k, x in acc.items())
print('best 6 (3-bit context, 8 classes):')
for r, k in res[:6]: print('  %-9s Tc=%-3d Tg=%-2d %+6.2f%%' % (k[0], k[1], k[2], r))
for name in ('parents', 'siblings'):
    print('\n%s: rows Tc, columns Tg' % name); print('       ' + ''.join('%8d' % t for t in TG))
    for tc in TC: print('  %4d ' % tc + ''.join('%+8.2f' % (100 * (acc[(name, tc, tg)] / one - 1)) for tg in TG))

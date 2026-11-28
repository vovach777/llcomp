# Does |Y| in the class only make up for a poor context? Its gain in U / V on top of: (a) own parent only,
# (b) Argon's pre-band context without Y (quad parents of 3 orientations + siblings), (c) (b) + row above of the band.
# 10 half-octave classes, order-0 entropy summed per class, levels 1-2, % vs one table per band. 12 images.
import sys, glob, numpy as np
exec(open(__file__.replace('y_ctx_gain.py', 'rice_parent.py')).read().split('R = {}')[0])
T = np.array([1, 2, 3, 4, 6, 8, 12, 16, 24])
def cls(a): return (a[..., None] >= T).sum(-1)
def Hk(z, c):
    key = c.ravel() * 4096 + np.minimum(z.ravel(), 4095); cnt = np.bincount(key, minlength=10 * 4096).reshape(10, 4096).astype(float); n = cnt.sum(1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'): t = np.where(cnt > 0, cnt * np.log2(np.where(n > 0, cnt / n, 1)), 0)
    return -t.sum()
A4 = lambda v: np.minimum(np.abs(v.astype(np.int64)), 4095)
def quad(P, h, w, own):
    P = A4(P); ph, pw = P.shape; x = np.arange(w); y = np.arange(h)
    px = np.minimum(x >> 1, pw - 1); pxn = np.clip(px + np.where(x & 1, 1, -1), 0, pw - 1)
    py = np.minimum(y >> 1, ph - 1); pyn = np.clip(py + np.where(y & 1, 1, -1), 0, ph - 1)
    c = P[np.ix_(py, px)]; hh = P[np.ix_(py, pxn)]; v = P[np.ix_(pyn, px)]
    return np.minimum((4 * c + 2 * hh + 2 * v + 4) >> 3 if own else (2 * c + hh + v + 2) >> 2, 2047)
def cross(S, h, w):
    S = A4(S); Sp = np.pad(S, 1, mode='edge'); r = (4 * Sp[1:-1, 1:-1] + Sp[:-2, 1:-1] + Sp[2:, 1:-1] + Sp[1:-1, :-2] + Sp[1:-1, 2:] + 4) >> 3
    out = np.zeros((h, w), np.int64); hh, ww = min(h, r.shape[0]), min(w, r.shape[1]); out[:hh, :ww] = r[:hh, :ww]
    if hh < h: out[hh:] = out[hh - 1]
    if ww < w: out[:, ww:] = out[:, ww - 1:ww]
    return np.minimum(out, 2047)
acc = {}; one = 0.0
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H); Bs = [bands(pl[p], W, lw, lh)[0] for p in range(3)]
    for p in (1, 2):
        B = Bs[p]
        for lev in (1, 2):
            for b in (1, 2, 3):
                v = B[(lev, b)]; h, w = v.shape; z = zz(v.astype(np.int64)); one += Hk(z, np.zeros_like(z))
                oo = [b] + [o for o in (1, 2, 3) if o != b]
                q0, q1, q2 = (quad(B[(lev + 1, o)], h, w, i == 0) for i, o in enumerate(oo))
                sib = [cross(B[(lev, o)], h, w) for o in (1, 2, 3) if o < b]
                ys = cross(Bs[0][(lev, b)], h, w)
                a = A4(v); up = np.zeros_like(a); up[1:] = a[:-1]
                pre = (4 * q0 + 2 * q1 + 2 * q2 + 4) >> 3 if b == 1 else ((4 * q0 + q1 + q2 + 2 * sib[0] + 4) >> 3 if b == 2 else (6 * q0 + 2 * q1 + 2 * q2 + 3 * sib[0] + 3 * sib[1] + 8) >> 4)
                pu = (3 * pre + up + 2) >> 2                                  # (c): pre-band + row above
                cands = {'(a) own parent': q0, '(a)+Y': (q0 + ys + 1) >> 1,
                         '(b) pre-band (Argon, no Y)': pre, '(b)+Y': (5 * pre + 3 * ys + 4) >> 3,
                         '(c) pre-band + row above': pu, '(c)+Y': (5 * pu + 3 * ys + 4) >> 3}
                for k, act in cands.items(): acc[k] = acc.get(k, 0.0) + Hk(z, cls(act))
print('U, V only, levels 1-2, 10 half-octave classes; order-0 entropy vs one table per band')
for k, x in acc.items(): print('  %-30s %+6.2f%%' % (k, 100 * (x / one - 1)))

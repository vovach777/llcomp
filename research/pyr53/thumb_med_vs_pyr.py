# On the LL 128 thumbnail only: ideal (order-0, no header) entropy of MED residuals (one table per plane)
# against a full 5/3 decomposition of that same thumbnail (one table per subband per plane, deepest LL by MED).
# The 5/3 here is the codec's (rows then columns, mirror edges, predict (a+b)>>1, update (a+b+2)>>2); checked
# against the codec's own deeper levels (XDUMP at MINS=16) where they exist.
# usage: python3 thumb_med_vs_pyr.py dir_xd128 [dir_xd16]
import sys, glob, os, numpy as np
from ll_stop import levels, bands

def H0(z):
    _, c = np.unique(z, return_counts=True); n = c.sum(); return float(-(c * np.log2(c / n)).sum())
def zz(v): return np.where(v >= 0, 2 * v, -2 * v - 1)
def med_res(v):
    v = v.astype(np.int64); P = np.pad(v, ((1, 0), (1, 1)), mode='edge')
    a = P[1:, :-2].copy(); b = P[:-1, 1:-1]; c = P[:-1, :-2]; a[:, 0] = b[:, 0]
    mx = np.maximum(a, b); mn = np.minimum(a, b)
    r = v - np.where(c >= mx, mn, np.where(c <= mn, mx, a + b - c))
    r[0, 0] = v[0, 0]; return r

def lift1d(x):  # along last axis; returns (low, high)
    n = x.shape[-1]
    if n < 2: return x.copy(), x[..., :0].copy()
    E = x[..., 0::2].astype(np.int64); O = x[..., 1::2].astype(np.int64)
    ne, no = E.shape[-1], O.shape[-1]
    Eb = np.concatenate([E[..., 1:], E[..., -1:]], -1)[..., :no]          # E[i+1], missing -> E[i]
    O = O - ((E[..., :no] + Eb) >> 1)
    Ol = np.concatenate([O[..., :1], O], -1)[..., :ne]                     # O[i-1], O[-1] := O[0]
    Oc = np.concatenate([O, O[..., -1:]], -1)[..., :ne]                    # O[i],   O[no] := O[no-1]
    E = E + ((Ol + Oc + 2) >> 2)
    return E, O

def decompose(v):
    out = []; cur = v.astype(np.int64)
    while min(cur.shape) > 1:
        L, H = lift1d(cur)
        LL, LHv = lift1d(L.T); HLv, HHv = lift1d(H.T)
        out.append((HLv.T, LHv.T, HHv.T)); cur = LL.T
    return cur, out

if __name__ == '__main__':
    rows = []; T = {}
    x16 = sys.argv[2] if len(sys.argv) > 2 else None; checked = 0
    for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
        name = os.path.basename(fn)[:-4]
        hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
        pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H, 128); L = len(lw) - 1
        if x16:
            p16 = np.fromfile(os.path.join(x16, name + '.bin'), dtype=np.int16, offset=8).reshape(3, H, W); lw6, lh6 = levels(W, H, 16)
        med = 0.0; depth = {}; n = 0
        for p in range(3):
            ll = bands(pl[p], W, lw, lh)[0][(L + 1, 0)].astype(np.int64); n = ll.size
            med += H0(zz(med_res(ll)).ravel())
            top, det = decompose(ll)
            if x16:   # codec's own levels below LL 128: L+1 .. 6
                B6, L6 = bands(p16[p], W, lw6, lh6)
                for k, (hl, lh_, hh) in enumerate(det):
                    lev = L + 1 + k
                    if lev > L6: break
                    for b, arr in ((1, hl), (2, lh_), (3, hh)):
                        assert np.array_equal(B6[(lev, b)], arr), (name, p, lev, b); checked += 1
            # entropy for every depth d (d levels of 5/3 on the thumbnail, then MED on what is left)
            cur = ll; acc = 0.0
            depth[0] = depth.get(0, 0) + H0(zz(med_res(ll)).ravel())
            for d, (hl, lh_, hh) in enumerate(det, 1):
                acc += sum(H0(zz(a).ravel()) for a in (hl, lh_, hh) if a.size)
                L_, Hh = lift1d(cur); cur = lift1d(L_.T)[0].T
                depth[d] = depth.get(d, 0) + acc + (H0(zz(med_res(cur)).ravel()) if cur.size > 1 else 16)
        full = max(depth); rows.append((name, ll.shape, med, depth[full], full, depth, n))
    print('| картинка | миниатюра | MED, байт | 5/3 полное, байт | уровней | 5/3 к MED | лучшая глубина |')
    print('|---|---|---|---|---|---|---|')
    S = {}
    for name, sh, med, full_b, full, depth, n in rows:
        best = min(depth, key=depth.get)
        print('| %s | %d×%d | %.0f | %.0f | %d | %+.1f%% | %d (%+.1f%%) |' % (name, sh[1], sh[0], med / 8, full_b / 8, full, 100 * (full_b / med - 1), best, 100 * (depth[best] / med - 1)))
        for d in range(0, 12): S[d] = S.get(d, 0) + depth[min(d, full)]
    m0 = S[0]
    print('\nвсего по глубине (уровней 5/3 на миниатюре, остаток MED):')
    for d in sorted(S):
        if d > max(r[4] for r in rows): break
        print('  %d: %.0f байт (%+.2f%%)' % (d, S[d] / 8, 100 * (S[d] / m0 - 1)))
    if x16: print('проверка против кодека: %d полос совпали' % checked)

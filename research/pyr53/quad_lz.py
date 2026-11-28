# Vladimir's idea: LZ77 over 2x2 quads of a detail band (match = offset back to an identical run of quads), fallback to
# a per-child code (Rice / FSE) when there is no match.  Question: how much do matches cover, and do they beat F3?
# For each band, quads in raster order; a run of L quads starting at i "matches" if the same L quads (signed values)
# occurred before inside a window of Wq quads.  For covered coefficients we compare their F3 cost
# (-log2 p(z | F3 class), the real per-child table) with a match cost of 1 flag + log2(Wq) offset + 4 length bits.
# Upper bound: greedy non-overlapping matches of exactly L quads; flag cost for literals is not charged.
# usage: python3 quad_lz.py dir_with_xdump_bins
import sys, glob, numpy as np
exec(open(__file__.rsplit('/', 1)[0] + '/rice_parent.py').read().split('R = {}')[0])

def cls_of(a, nt=9):
    a = np.asarray(a, np.int64); b = bitlen(a)
    c = np.where(b == 2, a, 2 * b - 2 + ((a >> np.maximum(b - 2, 0)) & 1))
    c = np.where(a <= 1, (a > 0).astype(np.int64), c)
    return np.minimum(c, nt)

def pad(a, h, w): return np.pad(a, ((0, h - a.shape[0]), (0, w - a.shape[1])), mode='edge')

def cost_bits(z, k):  # per-symbol cost of order-0 coding with one table per class
    key = k * 4096 + z; u, inv, c = np.unique(key, return_inverse=True, return_counts=True)
    kk, kc = np.unique(k, return_counts=True); nctx = kc[np.searchsorted(kk, u // 4096)]
    return -np.log2(c / nctx)[inv]

def prev_dist(keys):  # distance to the previous equal key (inf if none)
    o = np.argsort(keys, kind='stable'); ks = keys[o]
    d = np.full(len(keys), np.inf); same = ks[1:] == ks[:-1]
    d[o[1:][same]] = (o[1:] - o[:-1])[same]
    return d

Ls = (1, 2, 4, 8); Ws = (256, 4096, 65536)
tot_bits = 0.0; ncoef = 0
cov = {(L, W): 0 for L in Ls for W in Ws}; covz = dict(cov); f3c = {k: 0.0 for k in cov}; mcost = {k: 0.0 for k in cov}
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W)
    lw, lh = levels(W, H)
    for p in range(3):
        B, Lv = bands(pl[p], W, lw, lh)
        for lev in range(1, Lv):
            par = [B[(lev + 1, o)] for o in (1, 2, 3)]
            ph = max(a.shape[0] for a in par); pw = max(a.shape[1] for a in par)
            A = [np.minimum(np.abs(pad(a, ph, pw)), 2047) for a in par]
            for o in range(3):
                v = B[(lev, o + 1)]; h, w = (v.shape[0] // 2) * 2, (v.shape[1] // 2) * 2
                if h < 2 or w < 2: continue
                v = v[:h, :w].astype(np.int64); z = zz(v)
                o1, o2 = [i for i in range(3) if i != o]
                m = (2 * A[o] + A[o1] + A[o2] + 2) >> 2
                ys = np.arange(h); xs = np.arange(w)
                py = np.minimum(ys >> 1, ph - 1); px = np.minimum(xs >> 1, pw - 1)
                pyn = np.clip(py + np.where(ys & 1, 1, -1), 0, ph - 1); pxn = np.clip(px + np.where(xs & 1, 1, -1), 0, pw - 1)
                kc = cls_of((2 * m[np.ix_(py, px)] + m[np.ix_(py, pxn)] + m[np.ix_(pyn, px)] + 2) >> 2)
                cb = cost_bits(z.ravel(), kc.ravel()).reshape(h, w)
                tot_bits += cb.sum(); ncoef += h * w
                # quads in raster order: packed key of 4 signed values (clipped to 16 bits)
                c4 = np.clip(v, -32768, 32767) + 32768
                q = (c4[0::2, 0::2] << 48) | (c4[0::2, 1::2] << 32) | (c4[1::2, 0::2] << 16) | c4[1::2, 1::2]
                q = q.ravel(); qbits = (cb[0::2, 0::2] + cb[0::2, 1::2] + cb[1::2, 0::2] + cb[1::2, 1::2]).ravel()
                qzero = ((v[0::2, 0::2] == 0) & (v[0::2, 1::2] == 0) & (v[1::2, 0::2] == 0) & (v[1::2, 1::2] == 0)).ravel()
                n = len(q)
                for L in Ls:
                    if n < L: continue
                    # hash of L consecutive quads
                    hk = np.zeros(n - L + 1, np.uint64)
                    for j in range(L): hk = hk * np.uint64(1000003) ^ q[j:n - L + 1 + j].astype(np.uint64)
                    d = prev_dist(hk)
                    rb = np.convolve(qbits, np.ones(L), 'valid'); rz = np.convolve(qzero.astype(float), np.ones(L), 'valid') == L
                    for Wq in Ws:
                        ok = d <= Wq
                        # greedy non-overlapping: take starts at multiples of L (simple, pessimistic)
                        sel = ok & (np.arange(n - L + 1) % L == 0)
                        k = (L, Wq); cov[k] += int(sel.sum()) * 4 * L; covz[k] += int((sel & rz).sum()) * 4 * L
                        f3c[k] += float(rb[sel].sum()); mcost[k] += int(sel.sum()) * (1 + np.log2(Wq) + 4)
print('coefficients %d, F3 bits %.0f (%.3f b/coef)' % (ncoef, tot_bits, tot_bits / ncoef))
print(' L quads  window   covered   of them all-zero   F3 bits there   match bits   net vs F3 (of detail bits)')
for L in Ls:
    for Wq in Ws:
        k = (L, Wq)
        print('%5d %8d   %6.2f%%      %6.2f%%        %6.3f b/coef   %6.3f b/coef   %+6.2f%%' % (
            L, Wq, 100 * cov[k] / ncoef, 100 * covz[k] / max(cov[k], 1), f3c[k] / max(cov[k], 1), mcost[k] / max(cov[k], 1),
            100 * (mcost[k] - f3c[k]) / tot_bits))

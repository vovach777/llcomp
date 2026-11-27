# Plain Rice for the detail bands of a full 5/3 decomposition, k taken from the parent (same orientation, one level
# coarser, at (x/2, y/2)), against the order-0 entropy of one table per band (what FSE gets minus its header).
# Input: XDUMP files of pyr53_fse4x (int32 W, H, then 3 int16 planes after RCT + all 5/3 levels, xf16 in-place layout).
# usage: python3 rice_parent.py dir_with_bins
import sys, glob, numpy as np

def levels(W, H, mins=64):
    lw, lh = [W], [H]
    while min(lw[-1], lh[-1]) > mins and len(lw) < 7: lw.append((lw[-1] + 1) // 2); lh.append((lh[-1] + 1) // 2)
    return lw, lh

def bands(P, W, lw, lh):  # {(lev, b): 2D array}, lev 1 = finest details, b 1 HL, 2 LH, 3 HH; plus LL
    L = len(lw) - 1; out = {}
    def get(l, x0, w, h, r0, rs):
        rows = [((r0 + rs * y) << l) for y in range(h)]
        return P[rows, x0:x0 + w].astype(np.int32)
    out[(L + 1, 0)] = get(L, 0, lw[L], lh[L], 0, 1)
    for l in range(L - 1, -1, -1):
        w, h = lw[l], lh[l]; cw, ch = (w + 1) // 2, (h + 1) // 2
        out[(l + 1, 1)] = get(l, cw, w - cw, ch, 0, 2)
        out[(l + 1, 2)] = get(l, 0, cw, h - ch, 1, 2)
        out[(l + 1, 3)] = get(l, cw, w - cw, h - ch, 1, 2)
    return out, L

def zz(v): return np.where(v >= 0, 2 * v, -2 * v - 1)
def bitlen(a): return np.where(a > 0, np.floor(np.log2(np.maximum(a, 1))).astype(np.int64) + 1, 0)
def rice_bits(z, k, cap=24):
    q = z >> k; return np.where(q < cap, q + 1 + k, cap + 16)   # escape: cap unary bits + 16 raw
def H0(z):
    _, c = np.unique(z, return_counts=True); n = c.sum(); return float(-(c * np.log2(c / n)).sum())

def best(fn_bits):  # best of the signalled offsets
    return min(fn_bits(o) for o in range(-4, 4))

R = {}   # (lev, Y/C) -> [n, H0, rice static k, rice k(parent), rice k(parent, up, left), rice k(parent, up, up-left, up-right)]
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W)
    lw, lh = levels(W, H)
    for p in range(3):
        B, L = bands(pl[p], W, lw, lh)
        for (lev, b), v in B.items():
            if b == 0: continue
            z = zz(v).astype(np.int64); h, w = z.shape
            st = best(lambda o: rice_bits(z, np.full_like(z, max(0, int(np.log2(max(z.mean(), 1))) + o))).sum())
            if (lev + 1, b) in B:   # parent exists
                par = np.abs(B[(lev + 1, b)]); ys = np.minimum(np.arange(h) // 2, par.shape[0] - 1); xs = np.minimum(np.arange(w) // 2, par.shape[1] - 1)
                pa = par[np.ix_(ys, xs)]
                kp = lambda o: rice_bits(z, np.clip(bitlen(pa) + o, 0, 15)).sum()
                rp = best(kp)
                a = np.abs(v); up = np.zeros_like(a); up[1:] = a[:-1]; le = np.zeros_like(a); le[:, 1:] = a[:, :-1]
                m3 = (2 * pa + up + le + 2) // 4
                rn = best(lambda o: rice_bits(z, np.clip(bitlen(m3) + o, 0, 15)).sum())
                ul = np.zeros_like(a); ul[1:, 1:] = a[:-1, :-1]; ur = np.zeros_like(a); ur[1:, :-1] = a[:-1, 1:]
                m4 = (4 * pa + 2 * up + ul + ur + 4) // 8      # no left: rows independent
                ru = best(lambda o: rice_bits(z, np.clip(bitlen(m4) + o, 0, 15)).sum())
            else: rp = rn = ru = st    # coarsest detail level: no parent, static k
            key = (lev, 'Y' if p == 0 else 'C'); r = R.setdefault(key, [0, 0, 0, 0, 0, 0])
            r[0] += z.size; r[1] += H0(z); r[2] += st; r[3] += rp; r[4] += rn; r[5] += ru
tot = sum(r[1] for r in R.values())
print('level pl  share  H0 b/sym | Rice over H0: static k   k(parent)   k(parent,up,left)  k(parent,row above)')
for key in sorted(R):
    n, h0, st, rp, rn, ru = R[key]
    print('%4d %3s %6.1f%%  %6.3f   |   %+7.1f%%     %+7.1f%%     %+7.1f%%          %+7.1f%%' % (key[0], key[1], 100 * h0 / tot, h0 / n, 100 * (st / h0 - 1), 100 * (rp / h0 - 1), 100 * (rn / h0 - 1), 100 * (ru / h0 - 1)))
for lo in (1, 2, 3, 4):
    sel = [r for k, r in R.items() if k[0] >= lo]; h0 = sum(r[1] for r in sel)
    print('levels >= %d: %.1f%% of detail bits; Rice k(parent) %+.2f%% on them = %+.2f%% of detail bits; k(parent,up,left) %+.2f%% = %+.2f%%' % (
        lo, 100 * h0 / tot, 100 * (sum(r[3] for r in sel) / h0 - 1), 100 * (sum(r[3] for r in sel) - h0) / tot, 100 * (sum(r[4] for r in sel) / h0 - 1), 100 * (sum(r[4] for r in sel) - h0) / tot) + '; k(parent,row above) %+.2f%%' % (100 * (sum(r[5] for r in sel) / h0 - 1)))

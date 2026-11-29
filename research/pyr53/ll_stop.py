# Would it pay to stop the 5/3 pyramid early and code the LL of that level with a strong DPCM coder?
# For the LL band of XDUMP planes (pyr53_fse4x, xf16 in-place layout; dump made with the same MINS) this prints the
# bits of the LL under three coders, all without headers:
#   med1   MED residual, order-0 entropy of one table per plane (what the codec does now, minus the FSE header)
#   loco   JPEG-LS (LOCO-I) regular mode: MED + 365 gradient contexts + bias cancellation + adaptive Golomb k per
#          context, real bit cost (no run mode) - stands for a strong per-pixel coder like PALIC / our Huffman line
#   loco0  the same contexts, static conditional entropy (optimistic: free per-context tables)
# usage: python3 ll_stop.py MINS dir_with_bins
import sys, glob, numpy as np
# levels() / bands(): as in rice_parent.py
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
def H0(z):
    _, c = np.unique(z, return_counts=True); n = c.sum(); return float(-(c * np.log2(c / n)).sum())

def q9(d):  # LOCO-I gradient quantiser (thresholds 3, 7, 21 for 8-bit range)
    s = np.sign(d); a = np.abs(d)
    return s * np.select([a == 0, a < 3, a < 7, a < 21], [0, 1, 2, 3], 4)

def loco(v):
    v = v.astype(np.int64); h, w = v.shape
    P = np.pad(v, ((1, 0), (1, 1)), mode='edge')       # row -1 = row 0, col -1 = col 0, col w = col w-1
    a = P[1:, :-2]; b = P[:-1, 1:-1]; c = P[:-1, :-2]; d = P[:-1, 2:]
    a = a.copy(); a[:, 0] = b[:, 0]                       # left of column 0: use up
    mx = np.maximum(a, b); mn = np.minimum(a, b)
    med = np.where(c >= mx, mn, np.where(c <= mn, mx, a + b - c))
    g1, g2, g3 = q9(d - b), q9(b - c), q9(c - a)
    sgn = np.where((g1 < 0) | ((g1 == 0) & (g2 < 0)) | ((g1 == 0) & (g2 == 0) & (g3 < 0)), -1, 1)
    ctx = ((g1 * sgn) * 81 + (g2 * sgn) * 9 + (g3 * sgn)).ravel() + 364   # 0..728, folded sign -> 365 used
    med = med.ravel(); x = v.ravel(); sg = sgn.ravel()
    # sequential pass: bias cancellation per context (LOCO-I B/N update) and adaptive frequency per context
    B = np.zeros(729, np.int64); N = np.ones(729, np.int64); C = np.zeros(729, np.int64)
    res = np.empty(x.size, np.int64)
    Aa = np.full(729, 4, np.int64); bits = 0.0                          # JPEG-LS: A = sum |e| per context, N count
    for i in range(x.size):
        k = ctx[i]; p = med[i] + (C[k] if sg[i] > 0 else -C[k])
        e = (x[i] - p) * sg[i]; res[i] = e
        g = 0
        while (N[k] << g) < Aa[k]: g += 1
        m = 2 * e if e >= 0 else -2 * e - 1                              # LOCO-I map (no k==0 special case)
        q = m >> g
        bits += (q + 1 + g) if q < 32 else (32 + 1 + 16)                  # escape: 32 unary + raw 16
        Aa[k] += abs(e); B[k] += e; N[k] += 1
        if N[k] == 64: Aa[k] >>= 1; B[k] >>= 1; N[k] >>= 1
        if B[k] <= -N[k]: C[k] -= 1; B[k] += N[k]
        elif B[k] > 0: C[k] += 1; B[k] -= N[k]
    st = 0.0
    zr = zz(res)
    for k in np.unique(ctx): st += H0(zr[ctx == k])
    return bits, st

if __name__ == '__main__':
    mins = int(sys.argv[1]); tot = {}
    for fn in sorted(glob.glob(sys.argv[2] + '/*.bin')):
        hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
        pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W)
        lw, lh = levels(W, H, mins)
        for p in range(3):
            Bd, L = bands(pl[p], W, lw, lh); ll = Bd[(L + 1, 0)]
            # med1: same MED as loco without contexts
            v = ll.astype(np.int64); Pp = np.pad(v, ((1, 0), (1, 1)), mode='edge')
            a = Pp[1:, :-2].copy(); b = Pp[:-1, 1:-1]; c = Pp[:-1, :-2]; a[:, 0] = b[:, 0]
            mx = np.maximum(a, b); mn = np.minimum(a, b); med = np.where(c >= mx, mn, np.where(c <= mn, mx, a + b - c))
            m1 = H0(zz(v - med).ravel()); ad, st = loco(ll)
            key = 'Y' if p == 0 else 'C'; r = tot.setdefault(key, [0, 0.0, 0.0, 0.0]); r[0] += ll.size; r[1] += m1; r[2] += ad; r[3] += st
    for k, (n, m1, ad, st) in tot.items():
        print(f"{k} n={n:9d}  med1 {m1/8:11.0f} B ({m1/n:.3f} b/px)  loco {ad/8:11.0f} B ({ad/n:.3f}, {100*(ad/m1-1):+.1f}%)  loco0 {st/8:11.0f} B ({st/n:.3f}, {100*(st/m1-1):+.1f}%)")
    m1 = sum(r[1] for r in tot.values()); ad = sum(r[2] for r in tot.values()); st = sum(r[3] for r in tot.values())
    print(f"ALL med1 {m1/8:.0f} B  loco {ad/8:.0f} B ({100*(ad/m1-1):+.1f}%)  loco0 {st/8:.0f} B ({100*(st/m1-1):+.1f}%)  saving loco {(m1-ad)/8:.0f} B")

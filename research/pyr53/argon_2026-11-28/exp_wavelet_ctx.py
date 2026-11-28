#!/usr/bin/env python3
"""
Comprehensive pre-band context study for pyr53 (levels 1-2, 12 CLIC images + sergio-rola-38758).
Exact same H0 / band extraction metric as pyr53/cross_ctx.py so numbers are 100% directly comparable!
"""
import sys, glob, os
import numpy as np

# Reuse exact levels, bands, zz, H0, bitlen from pyr53/rice_parent.py
rp_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pyr53", "rice_parent.py")
exec(open(rp_path).read().split("R = {}")[0])

def up2(a, h, w):
    return a[np.ix_(np.minimum(np.arange(h) // 2, a.shape[0] - 1),
                    np.minimum(np.arange(w) // 2, a.shape[1] - 1))]

def up2_interp(a, h, w):
    """
    Child-aware (2x2 quad) bilinear-like energy interpolation from parent grid a:
    Each child (y, x) gets 2*center + nearest_horiz_neighbor + nearest_vert_neighbor (all /4).
    For even x (dx=0), nearest horiz parent is px-1; for odd x (dx=1), px+1.
    For even y (dy=0), nearest vert parent is py-1; for odd y (dy=1), py+1.
    100% vectorizable and depends ONLY on parent plane!
    """
    ph, pw = a.shape
    ys = np.arange(h)
    xs = np.arange(w)
    py = np.minimum(ys // 2, ph - 1)
    px = np.minimum(xs // 2, pw - 1)
    dy = np.where((ys & 1) == 0, -1, 1)
    dx = np.where((xs & 1) == 0, -1, 1)
    py_n = np.clip(py + dy, 0, ph - 1)
    px_n = np.clip(px + dx, 0, pw - 1)
    c = a[np.ix_(py, px)]
    nh = a[np.ix_(py, px_n)]
    nv = a[np.ix_(py_n, px)]
    nd = a[np.ix_(py_n, px_n)]
    return c, nh, nv, nd

def nbr3x3(a):
    """Return 4-neighbor sum (N+S+W+E) and 8-neighbor max on same grid."""
    ap = np.pad(a, 1, mode='edge')
    n = ap[:-2, 1:-1]; s = ap[2:, 1:-1]; w = ap[1:-1, :-2]; e = ap[1:-1, 2:]
    nw = ap[:-2, :-2]; ne = ap[:-2, 2:]; sw = ap[2:, :-2]; se = ap[2:, 2:]
    s4 = n + s + w + e
    s8 = s4 + nw + ne + sw + se
    m4 = np.maximum(np.maximum(n, s), np.maximum(w, e))
    return n, s, w, e, s4, s8, m4

def fit(a, h, w):
    out = np.zeros((h, w), a.dtype)
    hh, ww = min(h, a.shape[0]), min(w, a.shape[1])
    out[:hh, :ww] = a[:hh, :ww]
    if hh < h: out[hh:, :] = out[hh - 1:hh, :]
    if ww < w: out[:, ww:] = out[:, ww - 1:ww]
    return out

def inv53_1d(lo, hi, n):
    """Exact integer inverse 5/3 lifting 1D (matches xf16.h)."""
    lo = lo.astype(np.int32).copy()
    hi = hi.astype(np.int32).copy()
    nh = n // 2
    nl = (n + 1) // 2
    if nh == 0:
        return lo
    # Undo update: s[i] -= (d[i-1] + d[i] + 2) >> 2
    d_l = np.empty(nl, dtype=np.int32)
    d_r = np.empty(nl, dtype=np.int32)
    d_l[0] = hi[0]
    d_l[1:] = hi[:nl - 1]
    d_r[:nh] = hi[:nh]
    if nl > nh:
        d_r[nh] = hi[nh - 1]
    lo -= (d_l + d_r + 2) >> 2
    # Undo predict: d[i] += (s[i] + s[i+1]) >> 1
    s_r = np.empty(nh, dtype=np.int32)
    s_r[:nh - 1] = lo[1:nh]
    s_r[nh - 1] = lo[nh] if nl > nh else lo[nh - 1]
    hi += (lo[:nh] + s_r) >> 1
    out = np.empty(n, dtype=np.int32)
    out[0::2] = lo
    out[1::2] = hi
    return out

def inv53_2d_vec(ll, hl, lh, hh, h, w):
    """Vectorized 2D inverse 5/3 from 4 subbands -> (h, w)."""
    nl_y, nh_y = (h + 1) // 2, h // 2
    nl_x, nh_x = (w + 1) // 2, w // 2
    # Columns first or rows first? In xf16.h fwd2_ip: rows first, then cols -> inv2_ip: cols first, then rows!
    def inv_cols(lo, hi, H):
        lo = lo.astype(np.int32).copy(); hi = hi.astype(np.int32).copy()
        nh = H // 2; nl = (H + 1) // 2
        if nh == 0: return lo
        d_l = np.vstack([hi[0:1], hi[:nl - 1]])
        d_r = hi[:nh] if nl == nh else np.vstack([hi[:nh], hi[nh - 1:nh]])
        lo -= (d_l + d_r + 2) >> 2
        s_r = lo[1:nh + 1] if nl > nh else np.vstack([lo[1:nh], lo[nh - 1:nh]])
        hi += (lo[:nh] + s_r) >> 1
        out = np.empty((H, lo.shape[1]), dtype=np.int32)
        out[0::2] = lo; out[1::2] = hi
        return out
    L = inv_cols(ll, lh, h)
    H_band = inv_cols(hl, hh, h)
    return inv_cols(L.T, H_band.T, w).T

def build_ll_pyramid(B, L, lw, lh):
    """Reconstruct LL at levels L, L-1, ..., 1 (known BEFORE decoding details at that level!)."""
    LL = {}
    LL[L + 1] = B[(L + 1, 0)].astype(np.int32)
    for lev in range(L, 1, -1):
        # LL[lev] has size (lh[lev-1], lw[lev-1]) = size of LL at level lev-1 (known BEFORE decoding level lev-1 details!)
        LL[lev] = inv53_2d_vec(LL[lev + 1], B[(lev, 1)], B[(lev, 2)], B[(lev, 3)], lh[lev - 1], lw[lev - 1])
    return LL

def bitlen_half(a):
    """Half-octave class: 0->0, 1->1, 2->2, 3->3, 4..5->4, 6..7->5, 8..11->6, 12..15->7, ..."""
    b = bitlen(a)
    # for b >= 3: 2*b - 2 + ((a >> (b-2)) & 1)
    res = np.zeros_like(a)
    m1 = (b == 1); res[m1] = 1
    m2 = (b == 2); res[m2] = a[m2] # 2 or 3
    m3 = (b >= 3)
    b3 = b[m3]
    res[m3] = 2 * b3 - 2 + ((a[m3] >> (b3 - 2)) & 1)
    return res

def Hcls_oct(z, a, nc=6):
    cls = np.minimum(bitlen(a), nc - 1)
    return sum(H0(z[cls == c]) for c in np.unique(cls))

def Hcls_hoct(z, a, nc=12):
    cls = np.minimum(bitlen_half(a), nc - 1)
    return sum(H0(z[cls == c]) for c in np.unique(cls))

def Hcls_id(z, cls):
    return sum(H0(z[cls == c]) for c in np.unique(cls))

def run_suite(dump_dir):
    files = sorted(glob.glob(dump_dir + "/*.bin"))
    V = {}
    one = 0.0
    for fn in files:
        hd = np.fromfile(fn, dtype=np.int32, count=2)
        W, H = int(hd[0]), int(hd[1])
        pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W)
        lw, lh = levels(W, H)
        Bs = []; Ls = []; LLs = []
        for p in range(3):
            B, L = bands(pl[p], W, lw, lh)
            Bs.append(B); Ls.append(L)
            LLs.append(build_ll_pyramid(B, L, lw, lh))

        for p in range(3):
            B, L, LL = Bs[p], Ls[p], LLs[p]
            for lev in (1, 2):
                # Precompute parent 3x3 features on lev+1
                Praw = {o: np.abs(B[(lev + 1, o)]).astype(np.int64) for o in (1, 2, 3)}
                P_s4 = {}
                P_m4 = {}
                P_hv = {}
                for o in (1, 2, 3):
                    n, s, w_, e, s4, s8, m4 = nbr3x3(Praw[o])
                    P_s4[o] = s4
                    P_m4[o] = m4
                    P_hv[o] = (n + s, w_ + e)
                # Grandparent (lev+2) if available
                GPraw = {o: np.abs(B[(lev + 2, o)]).astype(np.int64) for o in (1, 2, 3)} if lev + 2 <= L else None

                # LL gradient at current level lev (same size as HL/LH/HH!)
                ll_cur = LL[lev + 1].astype(np.int64)
                ll_p = np.pad(ll_cur, 1, mode='edge')
                gx_ll = np.abs(ll_p[1:-1, 2:] - ll_p[1:-1, :-2]) // 2
                gy_ll = np.abs(ll_p[2:, 1:-1] - ll_p[:-2, 1:-1]) // 2
                # Second derivative (Laplacian / high-pass) of LL_lev along H and V
                lx_ll = np.abs(ll_p[1:-1, 2:] + ll_p[1:-1, :-2] - 2 * ll_cur) // 2
                ly_ll = np.abs(ll_p[2:, 1:-1] + ll_p[:-2, 1:-1] - 2 * ll_cur) // 2

                for b in (1, 2, 3):
                    v = B[(lev, b)]
                    z = zz(v).astype(np.int64)
                    h, w = z.shape
                    a = np.abs(v).astype(np.int64)
                    one += H0(z)

                    P = {o: up2(Praw[o], h, w) for o in (1, 2, 3)}
                    own = P[b]
                    oth = [P[o] for o in (1, 2, 3) if o != b]
                    sib_raw = [fit(np.abs(B[(lev, o)]).astype(np.int64), h, w) for o in (1, 2, 3) if o < b]

                    # Sibling 3x3 smoothed
                    sib_sm = []
                    for sr in sib_raw:
                        _, _, _, _, s4, _, _ = nbr3x3(sr)
                        sib_sm.append((4 * sr + s4 + 4) // 8)

                    # Parent 3x3 (same-grid 4-neighbor sum upsampled)
                    own_s4 = up2(P_s4[b], h, w)
                    own_m4 = up2(P_m4[b], h, w)
                    # Directional parent neighbors: along edge vs across edge
                    # For HL (b=1, vertical edges): along = N+S, across = W+E
                    # For LH (b=2, horizontal edges): along = W+E, across = N+S
                    p_ns, p_we = up2(P_hv[b][0], h, w), up2(P_hv[b][1], h, w)
                    p_along = p_ns if b == 1 else (p_we if b == 2 else (p_ns + p_we) // 2)
                    p_across = p_we if b == 1 else (p_ns if b == 2 else (p_ns + p_we) // 2)

                    # Child-aware 2x2 quad interpolation on own parent & other parents
                    c_own, nh_own, nv_own, nd_own = up2_interp(Praw[b], h, w)
                    quad_own = (4 * c_own + 2 * nh_own + 2 * nv_own + nd_own + 4) // 9
                    quad_oth = 0
                    for o in (1, 2, 3):
                        if o == b: continue
                        co, nho, nvo, ndo = up2_interp(Praw[o], h, w)
                        quad_oth = quad_oth + (2 * co + nho + nvo + 2) // 4

                    # Sibling sum
                    sib_sum = sum(sib_raw) if sib_raw else 0
                    sib_sm_sum = sum(sib_sm) if sib_sm else 0
                    nsib = len(sib_raw)

                    # LL directional gradient matching band b
                    gx = fit(gx_ll, h, w); gy = fit(gy_ll, h, w)
                    lx = fit(lx_ll, h, w); ly = fit(ly_ll, h, w)
                    if b == 1:   ll_g = (2 * gx + gy) // 3; ll_l = (2 * lx + ly) // 3
                    elif b == 2: ll_g = (2 * gy + gx) // 3; ll_l = (2 * ly + lx) // 3
                    else:        ll_g = (gx + gy) // 2;     ll_l = (lx + ly) // 2

                    # Cross-plane Y (already decoded for p > 0!)
                    if p > 0:
                        y_same = np.abs(Bs[0][(lev, b)]).astype(np.int64)
                        _, _, _, _, ys4, _, _ = nbr3x3(y_same)
                        y_sm = (4 * y_same + ys4 + 4) // 8
                    else:
                        y_same = None; y_sm = None

                    # Reference row-above
                    up = np.zeros_like(a); up[1:] = a[:-1]
                    ul = np.zeros_like(a); ul[1:, 1:] = a[:-1, :-1]
                    ur = np.zeros_like(a); ur[1:, :-1] = a[:-1, 1:]
                    cur_ref = (4 * own + 2 * up + ul + ur + 4) // 8

                    # Base Claude formula
                    base_c = (4 * own + oth[0] + oth[1] + 2 * sib_sum + 3 + 2 * nsib) // (6 + 2 * nsib)

                    # Candidate activity formulas (ALL strictly pre-band, no left/up!)
                    # 1. Parent 3x3 + others + smoothed siblings
                    f_p3x3 = (4 * own + own_s4 + oth[0] + oth[1] + 2 * sib_sm_sum + 5 + 2 * nsib) // (10 + 2 * nsib)
                    # 2. Quad child-aware interpolation + others + smoothed siblings
                    f_quad = (4 * quad_own + quad_oth + 2 * sib_sm_sum + 3 + 2 * nsib) // (6 + 2 * nsib)
                    # 3. Directional parent (along > across) + quad + smoothed siblings
                    f_dir = (6 * c_own + 2 * p_along + p_across + 2 * (oth[0] + oth[1]) + 4 * sib_sm_sum + 6 + 4 * nsib) // (13 + 4 * nsib)
                    # 4. With LL_lev directional gradient (known if inv53 is level-by-level!)
                    f_ll = (4 * quad_own + quad_oth + 2 * sib_sm_sum + 2 * ll_g + 4 + 2 * nsib) // (8 + 2 * nsib)
                    f_ll2 = (4 * quad_own + quad_oth + 3 * sib_sm_sum + 2 * ll_l + ll_g + 4 + 3 * nsib) // (9 + 3 * nsib)
                    # 5. Pure wavelet (no LL_lev) with max-spike guard (catches missed thin edges!)
                    f_max = (4 * quad_own + quad_oth + 2 * sib_sm_sum + own_m4 + 4 + 2 * nsib) // (7 + 2 * nsib)
                    # 6. With cross-plane Y -> U, V (no LL_lev needed!)
                    if p > 0:
                        f_y = (4 * quad_own + quad_oth + 2 * sib_sm_sum + 4 * y_sm + 5 + 2 * nsib) // (10 + 2 * nsib)
                        f_y_ll = (4 * quad_own + quad_oth + 2 * sib_sm_sum + 2 * ll_g + 4 * y_sm + 6 + 2 * nsib) // (12 + 2 * nsib)
                    else:
                        f_y = f_quad
                        f_y_ll = f_ll

                    tests = {
                        "REF: parent+row_above (6 oct)":            Hcls_oct(z, cur_ref, 6),
                        "BASE: own4+oth1+sib2 (6 oct)":             Hcls_oct(z, base_c, 6),
                        "BASE: own4+oth1+sib2 (8 oct)":             Hcls_oct(z, base_c, 8),
                        "BASE: own4+oth1+sib2 (12 half-oct)":       Hcls_hoct(z, base_c, 12),
                        "BASE: own4+oth1+sib2 (16 half-oct)":       Hcls_hoct(z, base_c, 16),
                        "A1: parent 3x3 + sib_sm (6 oct)":          Hcls_oct(z, f_p3x3, 6),
                        "A1: parent 3x3 + sib_sm (12 half-oct)":    Hcls_hoct(z, f_p3x3, 12),
                        "A2: quad2x2 interp + sib_sm (6 oct)":      Hcls_oct(z, f_quad, 6),
                        "A2: quad2x2 interp + sib_sm (8 oct)":      Hcls_oct(z, f_quad, 8),
                        "A2: quad2x2 interp + sib_sm (12 half-oct)":Hcls_hoct(z, f_quad, 12),
                        "A2: quad2x2 interp + sib_sm (16 half-oct)":Hcls_hoct(z, f_quad, 16),
                        "A3: dir parent + sib_sm (12 half-oct)":    Hcls_hoct(z, f_dir, 12),
                        "A4: quad + max4 guard (12 half-oct)":      Hcls_hoct(z, f_max, 12),
                        "B1: quad + LL_lev grad (6 oct)":           Hcls_oct(z, f_ll, 6),
                        "B1: quad + LL_lev grad (12 half-oct)":     Hcls_hoct(z, f_ll, 12),
                        "B1: quad + LL_lev grad (16 half-oct)":     Hcls_hoct(z, f_ll, 16),
                        "B2: quad + LL_lev lap+grad (12 half-oct)": Hcls_hoct(z, f_ll2, 12),
                        "C1: quad + Y->UV (6 oct)":                 Hcls_oct(z, f_y, 6),
                        "C1: quad + Y->UV (12 half-oct)":           Hcls_hoct(z, f_y, 12),
                        "C1: quad + Y->UV (16 half-oct)":           Hcls_hoct(z, f_y, 16),
                        "C2: quad + LL_lev + Y->UV (12 half-oct)":  Hcls_hoct(z, f_y_ll, 12),
                        "C2: quad + LL_lev + Y->UV (16 half-oct)":  Hcls_hoct(z, f_y_ll, 16),
                    }
                    for k, val in tests.items():
                        V[k] = V.get(k, 0.0) + val

    print(f"=== {dump_dir} ({len(files)} images), levels 1-2, H0 vs 1 table/band (no headers) ===")
    for k, x in V.items():
        print(f"  {k:<44s} {100*(x/one - 1):+6.2f}%")

if __name__ == "__main__":
    run_suite(sys.argv[1])

#!/usr/bin/env python3
"""
Deep dive for Tasks 2, 3, and 4:
- Task 2: Gradient (-1,0,1) vs contour with q levels; fixed vs octaves vs half-octaves vs per-band optimal DP thresholds.
- Task 3: 2x2 quad position / phase / asymmetric parent neighbor interpolation ablation.
- Task 4: Full forensic breakdown of sergio-rola-38758 (+16% vs J2K): per-band H0, sign correlation, horizontal diff in LH, etc.
"""
import sys, glob, os
import numpy as np

rp_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pyr53", "rice_parent.py")
exec(open(rp_path).read().split("R = {}")[0])
from exp_wavelet_ctx import up2, up2_interp, nbr3x3, fit, bitlen_half, Hcls_oct, Hcls_hoct, Hcls_id

def optimal_1d_thresholds(z, act, K, max_bin=64):
    """
    Exact 1D DP partitioning of quantized activity bins (0..max_bin-1) into K contiguous classes
    minimizing total H0(z | class) — upper bound on per-band threshold tuning!
    Quantizes activity into 64 fine quarter-octave-like bins first (fast & exact enough).
    """
    # Map act -> fine bin 0..max_bin-1 (quarter-octave)
    b = bitlen(act)
    fb = np.zeros_like(act)
    m1 = (b == 1); fb[m1] = 1
    m2 = (b == 2); fb[m2] = act[m2] # 2, 3
    m3 = (b >= 3)
    b3 = b[m3]
    fb[m3] = 4 * b3 - 8 + ((act[m3] >> np.maximum(b3 - 3, 0)) & 3)
    fb = np.minimum(fb, max_bin - 1)
    # Build per-bin histograms over z (cap z at 255 for DP speed, exact H0 evaluated on full z after!)
    zc = np.minimum(z, 255)
    # Only keep non-empty bins
    uniq_b = np.unique(fb)
    M = len(uniq_b)
    if M <= K:
        return sum(H0(z[fb == u]) for u in uniq_b)
    # Prefix histogram [M+1, 256]
    H = np.zeros((M + 1, 256), dtype=np.int64)
    for i, u in enumerate(uniq_b):
        H[i + 1] = H[i] + np.bincount(zc[fb == u], minlength=256)
    # Precompute interval entropy cost[i, j] for bin range [i, j)
    cost = np.full((M, M + 1), 1e30, dtype=np.float64)
    for i in range(M):
        for j in range(i + 1, M + 1):
            c = H[j] - H[i]
            n = c.sum()
            if n == 0:
                cost[i, j] = 0.0
            else:
                nz = c[c > 0]
                cost[i, j] = float(n * np.log2(n) - np.sum(nz * np.log2(nz)))
    dp = np.full((K + 1, M + 1), 1e30, dtype=np.float64)
    par = np.zeros((K + 1, M + 1), dtype=np.int32)
    dp[0, 0] = 0.0
    for k in range(1, K + 1):
        for j in range(k, M + 1):
            vals = dp[k - 1, k - 1:j] + cost[k - 1:j, j]
            idx = int(np.argmin(vals)) + (k - 1)
            dp[k, j] = vals[idx - (k - 1)]
            par[k, j] = idx
    # Backtrack and evaluate EXACT full-alphabet H0 on z
    cuts = []
    cur = M
    for k in range(K, 0, -1):
        prev = int(par[k, cur])
        cuts.append((uniq_b[prev], uniq_b[cur - 1]))
        cur = prev
    tot = 0.0
    for lo, hi in cuts:
        tot += H0(z[(fb >= lo) & (fb <= hi)])
    return tot

def analyze_tasks23(dump_dir):
    files = sorted(glob.glob(dump_dir + "/*.bin"))
    V = {}
    one = 0.0
    for fn in files:
        hd = np.fromfile(fn, dtype=np.int32, count=2)
        W, H = int(hd[0]), int(hd[1])
        pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W)
        lw, lh = levels(W, H)
        Bs = [bands(pl[p], W, lw, lh)[0] for p in range(3)]
        for p in range(3):
            B = Bs[p]
            for lev in (1, 2):
                Praw = {o: np.abs(B[(lev + 1, o)]).astype(np.int64) for o in (1, 2, 3)}
                for b in (1, 2, 3):
                    v = B[(lev, b)]; z = zz(v).astype(np.int64); h, w = z.shape
                    one += H0(z)
                    # Build C1 activity (quad2x2 + sib_sm + Y->UV) and A2 (intra-plane only)
                    c_own, nh_own, nv_own, nd_own = up2_interp(Praw[b], h, w)
                    quad_own = (4 * c_own + 2 * nh_own + 2 * nv_own + nd_own + 4) // 9
                    quad_oth = 0
                    for o in (1, 2, 3):
                        if o == b: continue
                        co, nho, nvo, ndo = up2_interp(Praw[o], h, w)
                        quad_oth = quad_oth + (2 * co + nho + nvo + 2) // 4
                    sib_raw = [fit(np.abs(B[(lev, o)]).astype(np.int64), h, w) for o in (1, 2, 3) if o < b]
                    sib_sm = [(4 * sr + nbr3x3(sr)[4] + 4) // 8 for sr in sib_raw]
                    nsib = len(sib_sm); sib_sm_sum = sum(sib_sm) if sib_sm else 0
                    f_a2 = (4 * quad_own + quad_oth + 2 * sib_sm_sum + 3 + 2 * nsib) // (6 + 2 * nsib)
                    if p > 0:
                        y_same = np.abs(Bs[0][(lev, b)]).astype(np.int64)
                        y_sm = (4 * y_same + nbr3x3(y_same)[4] + 4) // 8
                        f_c1 = (4 * quad_own + quad_oth + 2 * sib_sm_sum + 4 * y_sm + 5 + 2 * nsib) // (10 + 2 * nsib)
                    else:
                        f_c1 = f_a2

                    # --- Task 2: Gradient (-1,0,1 -> act<=1) vs contour with q levels, and threshold methods ---
                    # Vladimir's idea: grad (act <= 1 -> 1 or 2 classes) + contour q levels, vs octaves, vs half-octaves, vs per-band DP
                    # Fixed gradient+contour 8 classes: [0], [1], [2..3], [4..7], [8..15], [16..31], [32..63], [64+] == 8 octaves!
                    # Split gradient (0 vs 1) + 6 contour half-octaves (2,3, 4-5,6-7, 8-11,12-15, 16-23,24-31, 32-47,48+) == 12 half-octaves!
                    # Test Vladimir's 2-part (grad/contour bit for own vs others) expanded with q levels of contour strength:
                    own_gt1 = (c_own >= 2).astype(np.int64)
                    oth_gt1 = (quad_oth >= 3).astype(np.int64)
                    # 12 classes: (grad_own=0 -> 4 classes by oth_q), (grad_own=1 -> 8 classes by contour strength)
                    cls_vlad12 = np.where(c_own <= 1, np.minimum(bitlen(f_c1), 3), 4 + np.minimum(bitlen_half(f_c1), 7))

                    # --- Task 3: Quad 2x2 position / phase tests ---
                    ys = (np.arange(h) & 1)[:, None]
                    xs = (np.arange(w) & 1)[None, :]
                    qpos = (ys * 2 + xs) # 0..3
                    # Parity across filter: x&1 for HL(b=1), y&1 for LH(b=2), (x^y)&1 for HH(b=3)
                    qpar = xs if b == 1 else (ys if b == 2 else (xs ^ ys))
                    # Parent isotropic 3x3 vs asymmetric quad interpolation (already compared), now check adding qpar (2x6=12 classes)
                    cls_a2_6 = np.minimum(bitlen(f_a2), 5)
                    cls_a2_6x2par = cls_a2_6 * 2 + qpar
                    # Also check 4-class activity x 4 quad positions = 16 classes
                    cls_a2_4x4pos = np.minimum(bitlen(f_a2), 3) * 4 + qpos
                    # Check pure parent center (no interp) 6 octaves vs +quad interp 6 octaves vs +qpar 12 classes
                    p_iso = (4 * up2(Praw[b], h, w) + up2(nbr3x3(Praw[b])[4], h, w) + up2(Praw[1 if b!=1 else 2], h, w) + up2(Praw[3 if b!=3 else 2], h, w) + 2 * sib_sm_sum + 5 + 2 * nsib) // (10 + 2 * nsib)

                    res = {
                        "T2: C1 6 octaves (fixed)":            Hcls_oct(z, f_c1, 6),
                        "T2: C1 8 octaves (fixed)":            Hcls_oct(z, f_c1, 8),
                        "T2: C1 12 half-octaves (fixed)":      Hcls_hoct(z, f_c1, 12),
                        "T2: C1 16 half-octaves (fixed)":      Hcls_hoct(z, f_c1, 16),
                        "T2: C1 6 classes DP-optimal/band":    optimal_1d_thresholds(z, f_c1, 6),
                        "T2: C1 8 classes DP-optimal/band":    optimal_1d_thresholds(z, f_c1, 8),
                        "T2: C1 12 classes DP-optimal/band":   optimal_1d_thresholds(z, f_c1, 12),
                        "T2: Vladimir grad+contour 12 cl":     Hcls_id(z, cls_vlad12),
                        "T3: iso parent 3x3 (6 oct)":          Hcls_oct(z, p_iso, 6),
                        "T3: quad2x2 interp A2 (6 oct)":       Hcls_oct(z, f_a2, 6),
                        "T3: quad2x2 interp A2 (12 half-oct)": Hcls_hoct(z, f_a2, 12),
                        "T3: A2 6oct x 2 quad-parity (12 cl)": Hcls_id(z, cls_a2_6x2par),
                        "T3: A2 4oct x 4 quad-pos (16 cl)":    Hcls_id(z, cls_a2_4x4pos),
                    }
                    for k, val in res.items():
                        V[k] = V.get(k, 0.0) + val

    print(f"=== Tasks 2 & 3 on {dump_dir} ({len(files)} images), levels 1-2 ===")
    for k, x in V.items():
        print(f"  {k:<40s} {100*(x/one - 1):+6.2f}%")

def analyze_sergio(dump_path):
    hd = np.fromfile(dump_path, dtype=np.int32, count=2)
    W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(dump_path, dtype=np.int16, offset=8).reshape(3, H, W)
    lw, lh = levels(W, H)
    print(f"\n=== Task 4: Forensic breakdown of sergio-rola-38758 ({W}x{H}, L={len(lw)-1}) ===")
    tot_h0 = 0.0
    for p, pname in enumerate(["Y", "U", "V"]):
        B, L = bands(pl[p], W, lw, lh)
        for lev in (1, 2, 3):
            for b, bname in ((1, "HL"), (2, "LH"), (3, "HH")):
                v = B[(lev, b)]; z = zz(v).astype(np.int64)
                h0 = H0(z)
                if lev <= 2: tot_h0 += h0
                # Check horizontal and vertical sign correlation & value correlation!
                # 1. Correlation of signed values along row (x vs x-1) and col (y vs y-1)
                vf = v.astype(np.float64)
                rx = np.corrcoef(vf[:, 1:].ravel(), vf[:, :-1].ravel())[0, 1]
                ry = np.corrcoef(vf[1:, :].ravel(), vf[:-1, :].ravel())[0, 1]
                # 2. Correlation of magnitudes |v|
                af = np.abs(vf)
                ax = np.corrcoef(af[:, 1:].ravel(), af[:, :-1].ravel())[0, 1]
                ay = np.corrcoef(af[1:, :].ravel(), af[:-1, :].ravel())[0, 1]
                # 3. Entropy if we do simple horizontal diff (v[x] - v[x-1]) or vertical diff (v[y] - v[y-1])
                dh = np.empty_like(v); dh[:, 0] = v[:, 0]; dh[:, 1:] = v[:, 1:] - v[:, :-1]
                dv = np.empty_like(v); dv[0, :] = v[0, :]; dv[1:, :] = v[1:, :] - v[:-1, :]
                h0_dh = H0(zz(dh).astype(np.int64))
                h0_dv = H0(zz(dv).astype(np.int64))
                # 4. Oracle 1-step left-neighbor context (6 octaves of |left|) and 2D (left+up) context
                a = np.abs(v).astype(np.int64)
                left = np.zeros_like(a); left[:, 1:] = a[:, :-1]
                up = np.zeros_like(a); up[1:, :] = a[:-1, :]
                h_left = Hcls_oct(z, left, 8)
                h_lu = Hcls_oct(z, (left + up + 1) // 2, 8)
                # 5. Sign predictability from left/up non-zero neighbor
                nz_x = (v[:, 1:] != 0) & (v[:, :-1] != 0)
                same_sx = np.mean((v[:, 1:][nz_x] > 0) == (v[:, :-1][nz_x] > 0)) if nz_x.any() else 0.5
                nz_y = (v[1:, :] != 0) & (v[:-1, :] != 0)
                same_sy = np.mean((v[1:, :][nz_y] > 0) == (v[:-1, :][nz_y] > 0)) if nz_y.any() else 0.5
                if p == 0 or (lev == 1 and b == 2):
                    print(f"  {pname} L{lev} {bname}: H0={h0/8/1024:6.1f}KB | r_val(x,y)=({rx:+.2f},{ry:+.2f}) r_abs=({ax:+.2f},{ay:+.2f}) | "
                          f"same_sgn(x,y)=({same_sx:.2f},{same_sy:.2f}) | diff_H={100*(h0_dh/h0-1):+5.1f}% diff_V={100*(h0_dv/h0-1):+5.1f}% | "
                          f"ctx_L={100*(h_left/h0-1):+5.1f}% ctx_LU={100*(h_lu/h0-1):+5.1f}%")

if __name__ == "__main__":
    analyze_tasks23("clic12_dumps")
    analyze_sergio("sergio_dumps/sergio-rola-38758.bin")

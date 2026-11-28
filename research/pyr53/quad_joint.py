# Vladimir's idea: code the 2x2 children of one parent as ONE symbol (vector symbol), so the dependence inside the
# quad is caught by the table itself instead of extra context bits.
# Reference: Argon's F3 class per child (ParCache + 2x2 interpolation, 10 half-octaves), one zigzag symbol per child.
# Joint: per quad, state of each child in {0, +1, -1, BIG} -> symbol 0..255, table chosen by a quad class
#        (parent activity m at the quad, optionally smoothed by its 4 neighbours); every BIG child then codes
#        |v| - 2 with its own F3 class plus one raw sign bit.  Same coefficients for both (bands cropped to even size).
# Order-0 entropy per (plane, band, class) table; header cost not counted (table counts printed).
# usage: python3 quad_joint.py dir_with_xdump_bins
import sys, glob, numpy as np
exec(open(__file__.rsplit('/', 1)[0] + '/rice_parent.py').read().split('R = {}')[0])
def cls_of(a, nt=9):   # same as quad_mask.py / Argon's act1_to_cls
    a = np.asarray(a, np.int64); b = bitlen(a)
    c = np.where(b == 2, a, 2 * b - 2 + ((a >> np.maximum(b - 2, 0)) & 1))
    c = np.where(a <= 1, (a > 0).astype(np.int64), c)
    return np.minimum(c, nt)

def pad(a, h, w): return np.pad(a, ((0, h - a.shape[0]), (0, w - a.shape[1])), mode='edge')

def Hctx(z, k):   # bits of order-0 coding of z with one table per value of k; also the table count
    key = k * 4096 + z; u, c = np.unique(key, return_counts=True)
    kk, kc = np.unique(k, return_counts=True); nctx = kc[np.searchsorted(kk, u // 4096)]
    return float(-(c * np.log2(c / nctx)).sum()), len(kk)

tot = {'F3 per child': 0.0, 'quad sym, class m': 0.0, 'quad sym, class m smoothed': 0.0}
parts = {'sym': 0.0, 'big': 0.0, 'sign': 0.0}
nt = {k: 0 for k in tot}; sy = {}; ncoef = 0; nquad = 0; nbig = 0
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W)
    lw, lh = levels(W, H)
    for p in range(3):
        B, L = bands(pl[p], W, lw, lh)
        for lev in range(1, L):
            par = [B[(lev + 1, o)] for o in (1, 2, 3)]
            ph = max(a.shape[0] for a in par); pw = max(a.shape[1] for a in par)
            A = [np.minimum(np.abs(pad(a, ph, pw)), 2047) for a in par]
            for o in range(3):
                v = B[(lev, o + 1)]; h, w = (v.shape[0] // 2) * 2, (v.shape[1] // 2) * 2
                if h < 2 or w < 2: continue
                v = v[:h, :w]; z = zz(v).astype(np.int64)
                o1, o2 = [i for i in range(3) if i != o]
                m = (2 * A[o] + A[o1] + A[o2] + 2) >> 2
                ys = np.arange(h); xs = np.arange(w)
                py = np.minimum(ys >> 1, ph - 1); px = np.minimum(xs >> 1, pw - 1)
                pyn = np.clip(py + np.where(ys & 1, 1, -1), 0, ph - 1); pxn = np.clip(px + np.where(xs & 1, 1, -1), 0, pw - 1)
                pv = (2 * m[np.ix_(py, px)] + m[np.ix_(py, pxn)] + m[np.ix_(pyn, px)] + 2) >> 2
                kc = cls_of(pv)
                b0, t0 = Hctx(z.ravel(), kc.ravel()); tot['F3 per child'] += b0; nt['F3 per child'] += t0
                # quads
                qy = np.minimum(np.arange(h // 2), ph - 1); qx = np.minimum(np.arange(w // 2), pw - 1)
                mq = m[np.ix_(qy, qx)]
                mp = np.pad(m, 1, mode='edge')
                ms = (4 * mq + mp[np.ix_(qy, qx + 1)] + mp[np.ix_(qy + 2, qx + 1)] + mp[np.ix_(qy + 1, qx)] + mp[np.ix_(qy + 1, qx + 2)] + 4) >> 3
                st = np.where(v == 0, 0, np.where(v == 1, 1, np.where(v == -1, 2, 3)))
                S = st[0::2, 0::2] * 64 + st[0::2, 1::2] * 16 + st[1::2, 0::2] * 4 + st[1::2, 1::2]
                big = np.abs(v) >= 2
                bb, _ = Hctx((np.abs(v[big]) - 2).ravel().astype(np.int64), kc[big].ravel()) if big.any() else (0.0, 0)
                nb = int(big.sum()); nbig += nb
                kqs = cls_of(ms)
                # magnitude states 0,1,2,3,BIG(>=4) + signs raw for nonzero; 625 symbols
                a4 = np.minimum(np.abs(v), 4); S5 = a4[0::2, 0::2] * 125 + a4[0::2, 1::2] * 25 + a4[1::2, 0::2] * 5 + a4[1::2, 1::2]
                big4 = np.abs(v) >= 4; nz = int((v != 0).sum())
                b4, _ = Hctx((np.abs(v[big4]) - 4).ravel().astype(np.int64), kc[big4].ravel()) if big4.any() else (0.0, 0)
                bs5, ts5 = Hctx(S5.ravel().astype(np.int64), kqs.ravel())
                tot.setdefault('quad 0..3+BIG4, signs raw', 0.0); nt.setdefault('quad 0..3+BIG4, signs raw', 0)
                tot['quad 0..3+BIG4, signs raw'] += bs5 + b4 + nz; nt['quad 0..3+BIG4, signs raw'] += ts5
                # hybrid: quad symbol (0,+-1,BIG) only where quad class <= T, per-child F3 elsewhere
                for T in (2, 4, 6):
                    nm = 'hybrid: quad if class<=%d' % T; tot.setdefault(nm, 0.0); nt.setdefault(nm, 0); sy.setdefault(nm, 0)
                    qm = kqs <= T; cm = np.repeat(np.repeat(qm, 2, 0), 2, 1)
                    bq, tq = Hctx(S[qm].ravel().astype(np.int64), kqs[qm].ravel()) if qm.any() else (0.0, 0)
                    bgq = big & cm
                    bbq, _ = Hctx((np.abs(v[bgq]) - 2).ravel().astype(np.int64), kc[bgq].ravel()) if bgq.any() else (0.0, 0)
                    bc, tc = Hctx(z[~cm].ravel(), kc[~cm].ravel()) if (~cm).any() else (0.0, 0)
                    tot[nm] += bq + bbq + int(bgq.sum()) + bc; nt[nm] += tq + tc; sy[nm] += int(qm.sum()) + int(bgq.sum()) + int((~cm).sum())
                sy.setdefault('quad 0..3+BIG4, signs raw', 0); sy['quad 0..3+BIG4, signs raw'] += S5.size + int(big4.sum())
                for name, kq in (('quad sym, class m', cls_of(mq)), ('quad sym, class m smoothed', cls_of(ms))):
                    bs, ts = Hctx(S.ravel().astype(np.int64), kq.ravel()); tot[name] += bs + bb + nb; nt[name] += ts + len(np.unique(kc[big]))
                    if name == 'quad sym, class m smoothed': parts['sym'] += bs; parts['big'] += bb; parts['sign'] += nb
                ncoef += h * w; nquad += (h // 2) * (w // 2)
base = tot['F3 per child']; F3_FILE = 32537481 * 8
print('coefficients %d, quads %d, BIG children %.1f%%' % (ncoef, nquad, 100 * nbig / ncoef))
print('variant                      tables  bits vs F3   ~ of file   symbols per coef')
for k in tot:
    s_ = 1.0 if k.startswith('F3') else (sy[k] / ncoef if k in sy else (nquad + nbig) / ncoef)
    print('%-32s %6d  %+7.2f%%    %+6.2f%%      %.3f' % (k, nt[k], 100 * (tot[k] / base - 1), 100 * (tot[k] - base) / F3_FILE, s_))
print('smoothed split: quad symbols %.1f%%, BIG remainders %.1f%%, signs %.1f%% of its bits' % tuple(100 * parts[x] / tot['quad sym, class m smoothed'] for x in ('sym', 'big', 'sign')))

# LL 128 thumbnail: HALIC predictor arsenal (plt2 hlc/README.md, palic-ctx/README.md) against MED and the full 5/3
# of the thumbnail, ideal order-0 entropy of zigzag residuals, one table per plane, no headers.
# a = left, b = up, c = up-left. Row 0 / column 0: left / up neighbour (as in hlc). Per plane the best mode is also
# picked (HALIC: one mode byte per plane of a block; the thumbnail is one block, 2 bits per plane ignored).
# usage: python3 thumb_halic_pred.py dir_xd128
import sys, glob, os, numpy as np
from ll_stop import levels, bands
from thumb_med_vs_pyr import H0, zz, decompose, med_res

def preds(v):
    v = v.astype(np.int64); P = np.pad(v, ((1, 0), (1, 0)), mode='constant')
    a = P[1:, :-1]; b = P[:-1, 1:]; c = P[:-1, :-1]
    mx = np.maximum(a, b); mn = np.minimum(a, b)
    out = {
        '0 MED': np.where(c >= mx, mn, np.where(c <= mn, mx, a + b - c)),
        '1 (2(a+b)-c)/3': np.trunc((2 * (a + b) - c) / 3).astype(np.int64),
        '2 (a+b+1)>>1': (a + b + 1) >> 1,
        '3 none': np.zeros_like(v),
        '(a+c+1)>>1': (a + c + 1) >> 1,
        'a (left)': a, 'b (up)': b, 'a+b-c': a + b - c,
    }
    for k, p in out.items():   # edges as hlc: row 0 by left, column 0 by up, (0,0) raw
        if k == '3 none': continue
        p = p.copy(); p[0, 1:] = v[0, :-1]; p[1:, 0] = v[:-1, 0]; p[0, 0] = 0; out[k] = p
    return {k: v - p for k, p in out.items()}

names = None; S = {}; best_sum = 0.0; pyr_sum = 0.0; rows = []
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    name = os.path.basename(fn)[:-4]
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H, 128); L = len(lw) - 1
    per = {}; best = 0.0; pyr = 0.0; picks = []
    for p in range(3):
        ll = bands(pl[p], W, lw, lh)[0][(L + 1, 0)]
        r = {k: H0(zz(e).ravel()) for k, e in preds(ll).items()}
        for k, b in r.items(): per[k] = per.get(k, 0) + b
        k0 = min((k for k in r if k[0] in '0123'), key=r.get); best += r[k0]; picks.append(k0[0])
        top, det = decompose(ll)
        ds = sum(H0(zz(a).ravel()) for t in det for a in t if a.size)
        pyr += ds + (H0(zz(med_res(top)).ravel()) if top.size > 1 else 16)
    names = list(per); rows.append((name, per, best, ''.join(picks), pyr))
    for k, b in per.items(): S[k] = S.get(k, 0) + b
    best_sum += best; pyr_sum += pyr
m = S['0 MED']
print('| предсказание | байт (12 миниатюр 128) | к MED |'); print('|---|---|---|')
for k in names: print('| %s | %.0f | %+.2f%% |' % (k, S[k] / 8, 100 * (S[k] / m - 1)))
print('| лучший из 0–3 на плоскость (как HALIC) | %.0f | %+.2f%% |' % (best_sum / 8, 100 * (best_sum / m - 1)))
print('| 5/3 до конца (миниатюры) | %.0f | %+.2f%% |' % (pyr_sum / 8, 100 * (pyr_sum / m - 1)))
print()
print('| картинка | MED | (2(a+b)-c)/3 | (a+b+1)>>1 | лучший HALIC (Y U V) | 5/3 |'); print('|---|---|---|---|---|---|')
for name, per, best, picks, pyr in rows:
    m0 = per['0 MED']
    print('| %s | %.0f | %+.1f%% | %+.1f%% | %+.1f%% (%s) | %+.1f%% |' % (name, m0 / 8, 100 * (per['1 (2(a+b)-c)/3'] / m0 - 1), 100 * (per['2 (a+b+1)>>1'] / m0 - 1), 100 * (best / m0 - 1), picks, 100 * (pyr / m0 - 1)))

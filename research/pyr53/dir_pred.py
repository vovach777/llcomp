# Detail bands of the finest levels: histograms, neighbour correlation along / across the band's direction, and
# order-0 entropy of the residual after predicting a coefficient from its neighbour (v - round(a * n), best a).
# HL = horizontal high-pass (vertical edges), LH = vertical high-pass (horizontal edges).
import sys, glob, numpy as np
exec(open(__file__.replace('dir_pred.py', 'rice_parent.py')).read().split('R = {}')[0])   # levels, bands, zz, H0
edges = [0, 1, 2, 3, 4, 8, 16, 32, 64, 10**9]; BN = {1: 'HL', 2: 'LH', 3: 'HH'}
A = (-0.75, -0.5, -0.375, -0.25, -0.125, 0.0, 0.125, 0.25, 0.5); acc = {}
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H)
    for p in range(3):
        B, L = bands(pl[p], W, lw, lh)
        for lev in (1, 2):
            for b in (1, 2, 3):
                v = B[(lev, b)].astype(np.int64); c = v[1:, 1:]; up = v[:-1, 1:]; le = v[1:, :-1]
                k = (lev, b, 'Y' if p == 0 else 'C'); a = acc.setdefault(k, {'n': 0, 'h0': 0, 'hist': np.zeros(9), 'cu': [], 'cl': [], 'mu': [], 'ml': [], 'au': np.zeros(len(A)), 'al': np.zeros(len(A)), 'sgu': 0, 'sgl': 0, 'nz': 0})
                a['n'] += c.size; a['h0'] += H0(zz(c)); m = np.abs(c)
                a['hist'] += [((m >= edges[i]) & (m < edges[i + 1])).sum() for i in range(9)]
                a['cu'].append(np.corrcoef(c.ravel(), up.ravel())[0, 1]); a['cl'].append(np.corrcoef(c.ravel(), le.ravel())[0, 1]); a['mu'].append(np.corrcoef(np.abs(c).ravel(), np.abs(up).ravel())[0, 1]); a['ml'].append(np.corrcoef(np.abs(c).ravel(), np.abs(le).ravel())[0, 1])
                for i, al in enumerate(A):
                    a['au'][i] += H0(zz(c - np.round(al * up).astype(np.int64))); a['al'][i] += H0(zz(c - np.round(al * le).astype(np.int64)))
                nz = (c != 0); a['nz'] += int((nz & (up != 0)).sum()); a['sgu'] += int(((np.sign(c) == np.sign(up)) & nz & (up != 0)).sum())
                a['sgl'] += int(((np.sign(c) == np.sign(le)) & nz & (le != 0)).sum())
print('band   corr(up) corr(left) | |v| corr up/left | same sign as up / left | H0 b/coef | predict from up: best a, H0 change | from left')
for k in sorted(acc):
    a = acc[k]; iu = int(np.argmin(a['au'])); il = int(np.argmin(a['al']))
    print('l%d %s %s   %+.3f    %+.3f   |  %.2f / %.2f    |   %4.1f%% / %4.1f%%       |  %.3f    |  a=%+.3f %+5.1f%%           | a=%+.3f %+5.1f%%' % (k[0], BN[k[1]], k[2],
        np.mean(a['cu']), np.mean(a['cl']), np.mean(a['mu']), np.mean(a['ml']), 100 * a['sgu'] / max(a['nz'], 1), 100 * a['sgl'] / max(a['nz'], 1), a['h0'] / a['n'],
        A[iu], 100 * (a['au'][iu] / a['h0'] - 1), A[il], 100 * (a['al'][il] / a['h0'] - 1)))
print('\nhistograms |e| share %, level 1, Y:')
for b in (3, 1, 2): h = acc[(1, b, 'Y')]['hist']; print(' ', BN[b], np.round(100 * h / h.sum(), 1).tolist())
for b in (3, 1, 2): h = acc[(1, b, 'C')]['hist']; print(' C', BN[b], np.round(100 * h / h.sum(), 1).tolist())

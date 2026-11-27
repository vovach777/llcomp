# Level-1 / level-2 detail bands: order-0 entropy with one table per band vs one table per 64x64 piece of the band
# (header not counted), and the |e| histograms of Y HH level 1 of one image: whole band vs its flattest and busiest pieces.
# usage: python3 hh_local.py xdump_dir [image-for-histograms]
import sys, glob, numpy as np
sys.argv += [''] if len(sys.argv) < 3 else []
exec(open(__file__.replace('hh_local.py', 'rice_parent.py')).read().split('R = {}')[0])   # levels, bands, zz, H0
T = 64; BN = {1: 'HL', 2: 'LH', 3: 'HH'}; acc = {}
edges = [0, 1, 2, 3, 4, 8, 16, 32, 64, 10**9]; lab = ['0', '1', '2', '3', '4-7', '8-15', '16-31', '32-63', '64+']
def hist(z): m = (z + 1) // 2; return [100.0 * ((m >= edges[i]) & (m < edges[i + 1])).mean() for i in range(9)]
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H)
    for p in range(3):
        B, L = bands(pl[p], W, lw, lh)
        for lev in (1, 2):
            for b in (1, 2, 3):
                z = zz(B[(lev, b)]).astype(np.int64); g = H0(z); loc = 0.0; pieces = []
                for y0 in range(0, z.shape[0], T):
                    for x0 in range(0, z.shape[1], T):
                        t = z[y0:y0 + T, x0:x0 + T]; loc += H0(t); pieces.append((t.mean(), t))
                k = (lev, b, 'Y' if p == 0 else 'C'); a = acc.setdefault(k, [0, 0, 0]); a[0] += g; a[1] += loc; a[2] += len(pieces)
                if sys.argv[2] and sys.argv[2] in fn and p == 0 and lev == 1 and b == 3:
                    pieces.sort(key=lambda q: q[0]); print('\nY HH level 1 of', fn.split('/')[-1], '|e| share %:', lab)
                    print('  whole band  %s  H0 %.2f b' % (np.round(hist(z), 1).tolist(), H0(z) / z.size))
                    for name, (mn, t) in (('flattest 64', pieces[0]), ('median 64', pieces[len(pieces) // 2]), ('busiest 64', pieces[-1])):
                        print('  %-11s %s  H0 %.2f b' % (name, np.round(hist(t), 1).tolist(), H0(t) / t.size))
tot = sum(a[0] for a in acc.values())
print('\nband        share of these bits   one table -> 64x64 tables (order-0, no header)')
for k in sorted(acc): a = acc[k]; print('  l%d %s %s   %5.1f%%   %+6.1f%%   (%d pieces)' % (k[0], BN[k[1]], k[2], 100 * a[0] / tot, 100 * (a[1] / a[0] - 1), a[2]))
print('  total %+.2f%%' % (100 * (sum(a[1] for a in acc.values()) / tot - 1)))

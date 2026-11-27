# Parent magnitude as the context-selection plane: detail bands of levels 1-2 coded with one of N tables chosen by
# the class of |parent| (or of parent + row above), order-0 entropy summed per class (no header), vs one table per
# band and vs one table per 64x64 piece. usage: python3 parent_ctx.py xdump_dir
import sys, glob, numpy as np
exec(open(__file__.replace('parent_ctx.py', 'rice_parent.py')).read().split('R = {}')[0])   # levels, bands, zz, H0, bitlen
def Hcls(z, cls):
    return sum(H0(z[cls == c]) for c in np.unique(cls))
NS = (2, 3, 4, 6, 8); res = {'one': 0, 'loc64': 0}; tabs = {}
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H)
    for p in range(3):
        B, L = bands(pl[p], W, lw, lh)
        for lev in (1, 2):
            for b in (1, 2, 3):
                v = B[(lev, b)]; z = zz(v).astype(np.int64); h, w = z.shape
                par = np.abs(B[(lev + 1, b)]); pa = par[np.ix_(np.minimum(np.arange(h) // 2, par.shape[0] - 1), np.minimum(np.arange(w) // 2, par.shape[1] - 1))]
                a = np.abs(v); up = np.zeros_like(a); up[1:] = a[:-1]; ul = np.zeros_like(a); ul[1:, 1:] = a[:-1, :-1]; ur = np.zeros_like(a); ur[1:, :-1] = a[:-1, 1:]
                act = (4 * pa + 2 * up + ul + ur + 4) // 8
                res['one'] += H0(z)
                res['loc64'] += sum(H0(z[y:y + 64, x:x + 64]) for y in range(0, h, 64) for x in range(0, w, 64))
                for n in NS:
                    for name, src in (('parent', pa), ('parent+up', act)):
                        cls = np.minimum(bitlen(src), n - 1)
                        res[(name, n)] = res.get((name, n), 0) + Hcls(z, cls)
one = res['one']
print('levels 1-2, all planes, 12 images; order-0 entropy vs one table per band (no headers)')
print('  64x64 local tables: %+.2f%%' % (100 * (res['loc64'] / one - 1)))
for n in NS:
    print('  %d classes: by |parent| %+.2f%%   by parent + row above %+.2f%%' % (n, 100 * (res[('parent', n)] / one - 1), 100 * (res[('parent+up', n)] / one - 1)))

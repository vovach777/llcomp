# What goes wrong with the parent alone as the class: per class (6 classes, bit_length of the activity), share of the
# coefficients, share of zeros, share of |e| >= 8, and bits; parent only vs parent + row above. Levels 1-2, 12 images.
import sys, glob, numpy as np
exec(open(__file__.replace('parent_halo.py', 'rice_parent.py')).read().split('R = {}')[0])   # levels, bands, zz, H0, bitlen
NC = 6; st = {}
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H)
    for p in range(3):
        B, L = bands(pl[p], W, lw, lh); pc = 'Y' if p == 0 else 'C'
        for lev in (1, 2):
            for b in (1, 2, 3):
                v = B[(lev, b)]; z = zz(v).astype(np.int64); h, w = z.shape; a = np.abs(v)
                par = np.abs(B[(lev + 1, b)]); pa = par[np.ix_(np.minimum(np.arange(h) // 2, par.shape[0] - 1), np.minimum(np.arange(w) // 2, par.shape[1] - 1))]
                up = np.zeros_like(a); up[1:] = a[:-1]; ul = np.zeros_like(a); ul[1:, 1:] = a[:-1, :-1]; ur = np.zeros_like(a); ur[1:, :-1] = a[:-1, 1:]
                for name, act in (('parent', pa), ('parent+up', (4 * pa + 2 * up + ul + ur + 4) // 8)):
                    cls = np.minimum(bitlen(act), NC - 1)
                    for c in range(NC):
                        m = cls == c
                        if not m.any(): continue
                        s = st.setdefault((pc, name, c), [0, 0, 0, 0.0]); s[0] += int(m.sum()); s[1] += int((a[m] == 0).sum()); s[2] += int((a[m] >= 8).sum()); s[3] += H0(z[m])
for pc in ('Y', 'C'):
    for name in ('parent', 'parent+up'):
        n = sum(st[(pc, name, c)][0] for c in range(NC) if (pc, name, c) in st); bits = sum(st[(pc, name, c)][3] for c in range(NC) if (pc, name, c) in st)
        print('\n%s, class from %s: total %.3f bits/coef' % (pc, name, bits / n))
        print('  class  share   zeros   |e|>=8   bits/coef')
        for c in range(NC):
            if (pc, name, c) not in st: continue
            s = st[(pc, name, c)]; print('  %d     %5.1f%%  %5.1f%%  %5.1f%%   %.3f' % (c, 100 * s[0] / n, 100 * s[1] / s[0], 100 * s[2] / s[0], s[3] / s[0]))

# How different are the subband histograms of the levels of a full 5/3 decomposition?
# Input: files written by `HIST=f.bin TS=100000 ptile img.ppm` (pyr53_tiles, whole image): per stream
# int32 plane, level (1 = finest details, L = LL), band (0 LL, 1 HL, 2 LH, 3 HH), n, then 1024 u32 counts of zigzag symbols.
# Prints, summed over all files: (1) the cost of coding level l with the histogram of level m, % over own order-0
# entropy (Y and chroma, per orientation); (2) total bits of a few table-sharing schemes vs one table per band.
import sys, glob, numpy as np

def load(fn):
    a = np.fromfile(fn, dtype=np.uint32).reshape(-1, 1028)
    d = {}
    for r in a:
        p, l, b, n = (int(x) for x in r[:4].view(np.int32)); d[(p, l, b)] = r[4:].astype(np.float64)
    return d

def H(c):  # order-0 entropy in bits of the counts
    n = c.sum(); c = c[c > 0]; return float(-(c * np.log2(c / n)).sum())

def CE(c, model):  # bits to code counts c with the distribution of `model` (smoothed so nothing is impossible)
    q = model + 0.5 * (model.sum() / 1e5 + 1e-9); q = q / q.sum(); m = c > 0
    return float(-(c[m] * np.log2(q[m])).sum())

files = sorted(glob.glob(sys.argv[1] + '/*.bin')); D = [load(f) for f in files]
BN = {1: 'HL', 2: 'LH', 3: 'HH'}; LMAX = 5
print('files:', len(files))
for pc, pname in ((0, 'Y'), (1, 'chroma')):
    planes = (0,) if pc == 0 else (1, 2)
    for b in (1, 2, 3):
        M = np.zeros((LMAX + 1, LMAX + 1)); OWN = np.zeros(LMAX + 1); OWNM = np.zeros((LMAX + 1, LMAX + 1))
        for d in D:
            for p in planes:
                for l in range(1, LMAX + 1):
                    if (p, l, b) not in d: continue
                    c = d[(p, l, b)]; OWN[l] += H(c)
                    for m in range(1, LMAX + 1):
                        if (p, m, b) in d: M[l, m] += CE(c, d[(p, m, b)]); OWNM[l, m] += H(c)
        print('\n%s %s: coding level l (rows) with the table of level m (columns), %% over own entropy' % (pname, BN[b]))
        print('      ' + ''.join('   m=%d' % m for m in range(1, LMAX + 1)) + '   bits share')
        tot = OWN[1:].sum()
        for l in range(1, LMAX + 1):
            if OWN[l] == 0: continue
            print('  l=%d ' % l + ''.join('%7.1f' % (100 * (M[l, m] / OWNM[l, m] - 1)) for m in range(1, LMAX + 1)) + '   %5.1f%%' % (100 * OWN[l] / tot))

# sharing schemes, total over all files, detail bands only (LL excluded), bits vs one table per (plane, level, band)
def scheme(key):
    own = sh = 0.0; ntab = set(); nown = 0
    for i, d in enumerate(D):
        groups = {}
        for (p, l, b), c in d.items():
            if b == 0: continue
            own += H(c); nown += 1; k = (i,) + key(p, l, b); groups.setdefault(k, []).append(c)
        for k, cs in groups.items(): sh += H(np.sum(cs, axis=0)); ntab.add(k)
    return own, sh, nown, len(ntab)
print('\nsharing schemes (detail bands, all files): entropy loss vs one table per band, tables per image')
S = [('per band (base)', lambda p, l, b: (p, l, b)),
     ('one table per orientation, all levels', lambda p, l, b: (p, b)),
     ('levels >= 3 share per orientation', lambda p, l, b: (p, b, min(l, 3))),
     ('levels >= 2 share per orientation', lambda p, l, b: (p, b, min(l, 2))),
     ('HL+LH+HH share per level', lambda p, l, b: (p, l)),
     ('HL+LH+HH share, levels >= 3 together', lambda p, l, b: (p, min(l, 3))),
     ('HL+LH+HH share, levels >= 2 together', lambda p, l, b: (p, min(l, 2))),
     ('one detail table per plane', lambda p, l, b: (p,)),
     ('U and V share (per band)', lambda p, l, b: (min(p, 1), l, b))]
for name, f in S:
    own, sh, nown, nt = scheme(f)
    print('  %-40s %+6.2f%%   %5.1f tables/image (was %.1f)' % (name, 100 * (sh / own - 1), nt / len(D), nown / len(D)))

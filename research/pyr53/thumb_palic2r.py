# LL 128 thumbnails as 8-bit RGB (clipped) PPM: palic-2r (our best Huffman codec, plt2 ctx5: PLR, and -s PLS/PLR)
# and pyr53 real bytes, against MED and full 5/3 on the same clipped thumbnails (RCT planes as palic-2r / pyr53),
# coded adaptively (class = bit length with adaptive counts + raw mantissa; MED: one context per plane, 5/3: one per
# subband; no headers).
# usage: python3 thumb_palic2r.py dir_ppm real_bytes.txt  (lines: "<coder> <file.ppm> <bytes>", coder P, P-s, pyr53)
import sys, glob, os, numpy as np
from PIL import Image
from thumb_med_vs_pyr import zz, med_res, lift1d

def adapt_bits(z):
    z = np.asarray(z, np.int64).ravel(); s = np.zeros_like(z); nz = z > 0; s[nz] = np.floor(np.log2(z[nz])).astype(np.int64) + 1
    cnt = np.ones(16); tot = 16.0; b = 0.0
    for v in s: b -= np.log2(cnt[v] / tot); cnt[v] += 1; tot += 1
    return b + np.maximum(s - 1, 0).sum()
def full53(v):
    cur = v.astype(np.int64); t = 0.0
    while min(cur.shape) > 1:
        L, Hh = lift1d(cur); LL, LH = lift1d(L.T); HL, HH = lift1d(Hh.T); cur = LL.T
        t += sum(adapt_bits(zz(a)) for a in (HL, LH, HH) if a.size)
    return t + cur.size * 16

real = {}
for l in open(sys.argv[2]):
    k, f, b = l.split(); real[(k, f)] = int(b)
cols = ['P', 'P-s', 'pyr53', 'MED', '5/3']
T = {c: 0.0 for c in cols}; rows = []
for fn in sorted(glob.glob(sys.argv[1] + '/*.ppm')):
    f = os.path.basename(fn); a = np.asarray(Image.open(fn).convert('RGB')).astype(np.int64)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]; Y = (R + 2 * G + B) >> 2; U = B - G; V = R - G
    r = {'P': real[('P', f)], 'P-s': real[('P-s', f)], 'pyr53': real[('pyr53', f)]}
    r['MED'] = sum(adapt_bits(zz(med_res(p))) for p in (Y, U, V)) / 8
    r['5/3'] = sum(full53(p) for p in (Y, U, V)) / 8
    rows.append((f[:-4], a.shape, r))
    for c in cols: T[c] += r[c]
print('| картинка | MED адапт. | 5/3 адапт. | palic-2r PLR | palic-2r -s | pyr53 (файл) |'); print('|---|---|---|---|---|---|')
for n, sh, r in rows: print('| %s | %.0f | %.0f | %d | %d | %d |' % (n, r['MED'], r['5/3'], r['P'], r['P-s'], r['pyr53']))
print('| **всего** | **%.0f** | **%.0f** | **%d** | **%d** | **%d** |' % tuple(T[c] for c in ['MED', '5/3', 'P', 'P-s', 'pyr53']))
print('| **к palic-2r PLR** | %+.1f%% | %+.1f%% | 0 | %+.1f%% | %+.1f%% |' % tuple(100 * (T[c] / T['P'] - 1) for c in ['MED', '5/3', 'P-s', 'pyr53']))

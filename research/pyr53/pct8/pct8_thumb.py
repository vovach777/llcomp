# LL 128 thumbnail: 8x8 block transforms from vovach777/pct (BinDCT, PCT, PPT, PPT2, Haar, DWT53 8x8; lifting,
# reversible, checked block by block) against the full 5/3 of the same thumbnail. Only the area of full 8x8 blocks
# is compared (the edge rows/columns left out for every transform). Ideal order-0 entropy, no headers.
# Blocks: one table per coefficient POSITION (64; layout-agnostic: Haar / DWT53 of the repo are in-place, PPT is a
# packet transform), per image and plane - generous to the blocks (64 tables over ~160 blocks overfit); also pooled
# per position over all images (per plane). 5/3: one table per subband per image and plane.
# usage: python3 pct8_thumb.py dir_xd128 path_to_blk8
import sys, os, glob, subprocess, tempfile, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/..')
from ll_stop import levels, bands
from thumb_med_vs_pyr import H0, zz, lift1d
NAMES = ['bindct', 'pct', 'ppt', 'ppt2', 'haar', 'dwt53']
oct_ = np.array([0, 1, 2, 2, 3, 3, 3, 3]); GRP = (oct_[:, None] * 4 + oct_[None, :]).ravel()   # row-octave*4 + col-octave
def adapt_bits(z):  # adaptive: class s = bit_length(zz) coded with adaptive counts (start 1 each, 16 classes) + s-1 raw bits
    z = np.asarray(z, np.int64).ravel(); s = np.zeros_like(z); nz = z > 0; s[nz] = np.floor(np.log2(z[nz])).astype(np.int64) + 1
    cnt = np.ones(16); tot = 16.0; b = 0.0
    for v in s: b -= np.log2(cnt[v] / tot); cnt[v] += 1; tot += 1
    return b + np.maximum(s - 1, 0).sum()
def full53_ad(v):
    cur = v.astype(np.int64); t = 0.0
    while min(cur.shape) > 1:
        L, Hh = lift1d(cur); LL, LH = lift1d(L.T); HL, HH = lift1d(Hh.T); cur = LL.T
        t += sum(adapt_bits(zz(a)) for a in (HL, LH, HH) if a.size)
    return t + cur.size * 16
def full53(v):
    cur = v.astype(np.int64); t = 0.0
    while min(cur.shape) > 1:
        L, Hh = lift1d(cur); LL, LH = lift1d(L.T); HL, HH = lift1d(Hh.T); cur = LL.T
        t += sum(H0(zz(a).ravel()) for a in (HL, LH, HH) if a.size)
    return t + cur.size * 16
tmp = tempfile.mkdtemp(); R = []; RA = []; POOL = {}
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    name = os.path.basename(fn)[:-4]
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H, 128); L = len(lw) - 1
    r = {k: 0.0 for k in NAMES + ['5/3']}; ra = {k: 0.0 for k in NAMES + ['5/3']}; px = 0
    for p in range(3):
        ll = bands(pl[p], W, lw, lh)[0][(L + 1, 0)]; h8, w8 = ll.shape[0] // 8 * 8, ll.shape[1] // 8 * 8
        c = np.ascontiguousarray(ll[:h8, :w8].astype(np.int16)); px += c.size
        raw = os.path.join(tmp, 'p.raw'); open(raw, 'wb').write(np.array([w8, h8], np.int32).tobytes() + c.tobytes())
        subprocess.run([sys.argv[2], raw, os.path.join(tmp, 'o')], check=True)
        for k in NAMES:
            co = np.fromfile(os.path.join(tmp, 'o_%s.bin' % k), dtype=np.int16, offset=8).astype(np.int64).reshape(-1, 64)
            ra[k] += sum(adapt_bits(zz(co[:, j])) for j in range(64))
            r[k] += sum(H0(zz(co[:, j])) for j in range(64)); POOL.setdefault((k, p), []).append(co)
        r['5/3'] += full53(c); ra['5/3'] += full53_ad(c)
    R.append((name, r, px // 3)); RA.append((name, ra))
hdr = ['5/3 полное'] + ['BinDCT', 'PCT', 'PPT', 'PPT2', 'Haar 8×8', '5/3 8×8']; keys = ['5/3'] + NAMES
print('| картинка | ' + ' | '.join(hdr) + ' |'); print('|---' * (len(hdr) + 1) + '|')
T = {k: 0.0 for k in keys}
for name, r, n in R:
    print('| %s | %.0f | ' % (name, r['5/3'] / 8) + ' | '.join('%+.1f%%' % (100 * (r[k] / r['5/3'] - 1)) for k in NAMES) + ' |')
    for k in keys: T[k] += r[k]
print('| **всего, байт** | **%.0f** | ' % (T['5/3'] / 8) + ' | '.join('**%.0f**' % (T[k] / 8) for k in NAMES) + ' |')
print('| **к 5/3** | 0 | ' + ' | '.join('**%+.2f%%**' % (100 * (T[k] / T['5/3'] - 1)) for k in NAMES) + ' |')

print()
print('Таблица на позицию, общая на все 12 миниатюр (по плоскости):')
for k in NAMES:
    b = sum(sum(H0(zz(np.concatenate(POOL[(k, p)])[:, j])) for j in range(64)) for p in range(3))
    print('  %-7s %.0f байт  %+.2f%% к 5/3' % (k, b / 8, 100 * (b / T['5/3'] - 1)))

print()
print('Адаптивное кодирование (класс ширины адаптивно, мантисса сырая; без таблиц и заголовков):')
print('| картинка | 5/3 полное | ' + ' | '.join(hdr[1:]) + ' |'); print('|---' * (len(hdr) + 1) + '|')
TA = {k: 0.0 for k in keys}
for name, r in RA:
    print('| %s | %.0f | ' % (name, r['5/3'] / 8) + ' | '.join('%+.1f%%' % (100 * (r[k] / r['5/3'] - 1)) for k in NAMES) + ' |')
    for k in keys: TA[k] += r[k]
print('| **всего, байт** | **%.0f** | ' % (TA['5/3'] / 8) + ' | '.join('**%.0f**' % (TA[k] / 8) for k in NAMES) + ' |')
print('| **к 5/3** | 0 | ' + ' | '.join('**%+.2f%%**' % (100 * (TA[k] / TA['5/3'] - 1)) for k in NAMES) + ' |')

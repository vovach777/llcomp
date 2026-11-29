# Per-image compression of the coarsest LL ("thumbnail") in pyr53 (MED + one FSE4 table per plane, bytes from STAT=1)
# against JPEG-LS (ll_stop.loco: MED + 365 contexts + bias cancellation + adaptive Golomb, real bits, no header).
# usage: python3 ll_bytes.py llbytes.txt MINS dir_with_bins     (llbytes.txt: "MINS name W H file_bytes LL_bytes")
import sys, os, numpy as np
from ll_stop import levels, bands, loco
rows = [l.split() for l in open(sys.argv[1])]; mins = sys.argv[2]; src = sys.argv[3]
print('| картинка | LL | LL, байт | бит/пиксель LL (RGB) | доля файла | JPEG-LS, байт | JPEG-LS к нашему |')
print('|---|---|---|---|---|---|---|')
T = [0, 0, 0, 0]
for m, name, W, H, fb, lb in rows:
    if m != mins: continue
    W, H, fb, lb = int(W), int(H), int(fb), float(lb)
    pl = np.fromfile(os.path.join(src, name + '.bin'), dtype=np.int16, offset=8).reshape(3, H, W)
    lw, lh = levels(W, H, int(mins)); L = len(lw) - 1
    jl = sum(loco(bands(pl[p], W, lw, lh)[0][(L + 1, 0)])[0] for p in range(3)) / 8
    n = lw[L] * lh[L]
    print('| %s | %d×%d | %d | %.2f | %.2f%% | %d | %+.1f%% |' % (name, lw[L], lh[L], lb, 8 * lb / n, 100 * lb / fb, jl, 100 * (jl / lb - 1)))
    T[0] += lb; T[1] += n; T[2] += fb; T[3] += jl
print('| **всего** | | **%d** | **%.2f** | **%.2f%%** | **%d** | **%+.1f%%** |' % (T[0], 8 * T[0] / T[1], 100 * T[0] / T[2], T[3], 100 * (T[3] / T[0] - 1)))

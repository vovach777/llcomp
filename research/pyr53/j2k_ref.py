# OpenJPEG lossless reference through Pillow: reversible 5/3, RCT on (mct=1 is required, Pillow defaults to mct=0),
# 6 resolution levels, 64x64 code blocks. usage: python3 j2k_ref.py img.ppm ...
import sys, io, time
import numpy as np
from PIL import Image
for p in sys.argv[1:]:
    im = Image.open(p).convert('RGB'); a = np.asarray(im)
    b = io.BytesIO(); t = time.time(); im.save(b, format='JPEG2000', irreversible=False, mct=1, num_resolutions=6); te = time.time() - t
    data = b.getvalue(); t = time.time(); d = np.asarray(Image.open(io.BytesIO(data)).convert('RGB')); td = time.time() - t
    n = a.shape[0] * a.shape[1]
    print('%s %dx%d J2K %d bytes %.3f bpp lossless=%s enc %.0f ms dec %.0f ms (%.1f MP/s)' % (p, a.shape[1], a.shape[0], len(data), 8 * len(data) / n, (d == a).all(), te * 1e3, td * 1e3, n / 1e6 / td))

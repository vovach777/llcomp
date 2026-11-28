# One parent covers a 2x2 quad of children. Where in the quad is the energy, depending on the parent's neighbours in
# its own band? For quads under a contour parent (|P| >= 2): share of the quad's |child| sum in the left / right column
# and top / bottom row, split by which parent neighbour is stronger (left vs right, up vs down). Levels 1-2, Y.
import sys, glob, numpy as np
exec(open(__file__.replace('quad_parent.py', 'rice_parent.py')).read().split('R = {}')[0])
BN = {1: 'HL', 2: 'LH', 3: 'HH'}; acc = {}
for fn in sorted(glob.glob(sys.argv[1] + '/*.bin')):
    hd = np.fromfile(fn, dtype=np.int32, count=2); W, H = int(hd[0]), int(hd[1])
    pl = np.fromfile(fn, dtype=np.int16, offset=8).reshape(3, H, W); lw, lh = levels(W, H)
    B, L = bands(pl[0], W, lw, lh)
    for lev in (1, 2):
        for b in (1, 2, 3):
            c = np.abs(B[(lev, b)]).astype(np.int64); P = np.abs(B[(lev + 1, b)]).astype(np.int64)
            ph, pw = min(P.shape[0], c.shape[0] // 2), min(P.shape[1], c.shape[1] // 2)
            q = c[:2 * ph, :2 * pw].reshape(ph, 2, pw, 2).transpose(0, 2, 1, 3)   # [py, px, dy, dx]
            Pc = P[1:ph - 1, 1:pw - 1]; q = q[1:ph - 1, 1:pw - 1]
            Pl, Pr, Pu, Pd = P[1:ph - 1, 0:pw - 2], P[1:ph - 1, 2:pw], P[0:ph - 2, 1:pw - 1], P[2:ph, 1:pw - 1]
            tot = q.sum((2, 3)); m = (Pc >= 2) & (tot > 0)
            left = q[..., :, 0].sum(-1); top = q[..., 0, :].sum(-1)
            for name, cond in (('left > right', Pl > Pr), ('right > left', Pr > Pl), ('up > down', Pu > Pd), ('down > up', Pd > Pu), ('all', np.ones_like(m))):
                k = (lev, b, name); a = acc.setdefault(k, [0, 0, 0, 0]); mm = m & cond
                a[0] += int(mm.sum()); a[1] += float(left[mm].sum()); a[2] += float(top[mm].sum()); a[3] += float(tot[mm].sum())
print('Y, quads under a contour parent: share of the quad energy in the LEFT column / TOP row of the quad')
for lev in (1, 2):
    for b in (1, 2, 3):
        print('l%d %s' % (lev, BN[b]))
        for name in ('all', 'left > right', 'right > left', 'up > down', 'down > up'):
            a = acc[(lev, b, name)]; print('   %-13s quads %7d   left col %5.1f%%   top row %5.1f%%' % (name, a[0], 100 * a[1] / a[3], 100 * a[2] / a[3]))

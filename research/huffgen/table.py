# Median over rounds of run.sh log -> markdown table: bpp, enc/dec MP/s (MB/s of RGB / 3), plus J2K / PALIC-2 bytes.
import sys, re, statistics, os
log, imgdir, j2k, plndir = sys.argv[1:5]
names = sorted(f[:-4] for f in os.listdir(imgdir) if f.endswith('.ppm'))
px = 0
for n in names:
    with open(os.path.join(imgdir, n + '.ppm'), 'rb') as f:
        t = f.read(64).split()
        px += int(t[1]) * int(t[2])
rows = {}
order = []
for line in open(log):
    p = line.split(None, 2)
    if len(p) < 3: continue
    name, s = p[1], p[2]
    if name not in rows: rows[name] = []; order.append(name)
    ok = 'all ok' in s
    m = re.search(r'([\d.]+) bpp\s+enc ([\d.]+) dec ([\d.]+) MB/s', s)
    if m: bpp, e, d = float(m[1]), float(m[2]) / 3, float(m[3]) / 3
    else:
        m = re.search(r'bytes (\d+) px (\d+) enc ([\d.]+) dec ([\d.]+) MP/s', s)
        bpp, e, d = int(m[1]) * 8 / int(m[2]), float(m[3]), float(m[4])
    rows[name].append((bpp, e, d, ok))
j = {}
for line in open(j2k):
    m = re.match(r'(\S+)\.ppm .* J2K (\d+) bytes', line)
    if m: j[m[1]] = int(m[2])
jb = sum(j[n] for n in names) * 8 / px
pb = sum(os.path.getsize(os.path.join(plndir, n + '.pln')) for n in names) * 8 / px
print(f'{len(names)} images, {px} px; J2K {jb:.4f} bpp, PALIC-2 .pln {pb:.4f} bpp\n')
print('| codec | bpp | vs J2K | enc MP/s | dec MP/s | rounds | round trip |')
print('|---|---|---|---|---|---|---|')
for n in order:
    r = rows[n]
    bpps = {round(x[0], 4) for x in r}
    print(f'| {n} | {r[0][0]:.4f}{"" if len(bpps)==1 else " (!)"} | {(r[0][0]/jb-1)*100:+.2f}% | '
          f'{statistics.median(x[1] for x in r):.1f} ({min(x[1] for x in r):.0f}–{max(x[1] for x in r):.0f}) | '
          f'{statistics.median(x[2] for x in r):.1f} ({min(x[2] for x in r):.0f}–{max(x[2] for x in r):.0f}) | {len(r)} | {"ok" if all(x[3] for x in r) else "FAIL"} |')

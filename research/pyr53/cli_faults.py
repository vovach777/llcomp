# pyr53 CLI cold decode: wall / user / sys / minor page faults over /tmp/p53/*.p53 (12 CLIC valid), startup on 1x1.
# usage: [GLIBC_TUNABLES=glibc.malloc.hugetlb=1:glibc.malloc.mmap_threshold=4294967295] python3 cli_faults.py ./pyr53
# 2026-11-30: 82.8k faults, sys ~180 ms of ~470 ms; THP tunable -> 9k faults, sys ~80 ms, 62 -> 80 MP/s; no zero-init of planes: no effect.
import subprocess, resource, time, sys, glob, os
b=sys.argv[1]; files=sorted(glob.glob('/tmp/p53/*.p53')); files=[f for f in files if 'tiny' not in f]
def run(args):
    r0=resource.getrusage(resource.RUSAGE_CHILDREN); t=time.perf_counter(); subprocess.run(args,stdout=subprocess.DEVNULL,check=True); dt=time.perf_counter()-t; r1=resource.getrusage(resource.RUSAGE_CHILDREN)
    return dt, r1.ru_minflt-r0.ru_minflt, (r1.ru_utime-r0.ru_utime), (r1.ru_stime-r0.ru_stime)
best=None
for rep in range(3):
    T=F=U=S=0
    for f in files:
        dt,fl,u,s=run([b,'dec',f,'/tmp/p53/out.ppm']); T+=dt;F+=fl;U+=u;S+=s
    if best is None or T<best[0]: best=(T,F,U,S)
T,F,U,S=best; px=29059261
tiny=min(run([b,'dec','/tmp/p53/tiny.p53','/tmp/p53/o1.ppm'])[0] for _ in range(5))
print(f"{os.path.basename(b)}: wall {T*1e3:.0f} ms ({px/T/1e6:.1f} MP/s) user {U*1e3:.0f} sys {S*1e3:.0f} ms, minor faults {F}, startup(1x1) {tiny*1e3:.1f} ms")

import numpy as np, collections, math
H=collections.defaultdict(lambda: np.zeros(512))
for line in open('hist.txt'):
    i,k,g,z,c=map(int,line.split()); H[(i,k,g)][z]+=c
npx=24*500*500
def ent(c):
    c=c[c>0]; n=c.sum(); return -(c*np.log2(c/n)).sum()
zmax={0:255,1:511,2:511}
res=collections.defaultdict(float); esc=collections.defaultdict(float); tot=0
for (i,k,g),h in H.items():
    tot+=h.sum()
    res['ideal full alphabet']+=ent(h)
    for E in (15,31,63):
        head=np.concatenate([h[:E],[h[E:].sum()]]); hm=ent(head); v=np.arange(512-E); t=h[E:]
        esc[E]+=t.sum()
        n=math.ceil(math.log2(zmax[k]-E+1))
        res[f'E={E:2d} raw tail (Y 8b, UV 9b)']+=hm+n*t.sum()
        best=min(((v>>kk)+1+kk)@t for kk in range(10))
        res[f'E={E:2d} Rice(k per group) tail']+=hm+best
        cls=np.floor(np.log2(v+1)).astype(int)            # exp-Golomb class 0..9, mantissa cls bits
        hc=np.bincount(cls,weights=t,minlength=10)
        res[f'E={E:2d} class model + mantissa']+=hm+ent(hc)+(cls*t).sum()
# Rice k per plane (shared by groups): recompute
for E in (15,31,63):
    for (i,k) in {(a,b) for a,b,_ in H}:
        ts=[H[(i,k,g)][E:] for g in range(8) if (i,k,g) in H]; t=sum(ts); v=np.arange(512-E)
        res[f'E={E:2d} Rice(k per plane) tail']+=min(((v>>kk)+1+kk)@t for kk in range(10))
        for g in range(8):
            if (i,k,g) in H: h=H[(i,k,g)]; res[f'E={E:2d} Rice(k per plane) tail']+=ent(np.concatenate([h[:E],[h[E:].sum()]]))
base=res['ideal full alphabet']
for key in sorted(res,key=lambda x:(x.split()[0],x)):
    print(f'{key:38s} {res[key]/npx:7.4f} bpp  {100*(res[key]/base-1):+6.2f}%')
for E in (15,31,63): print(f'escapes E={E}: {100*esc[E]/tot:.2f}% of symbols')
print()
# header per plane: 8 groups x (E+1) freqs x 2 B + 128 B states + tail params (Rice: 8 x 4 bit; class model: 8 x 10 x 2 B)
imgs=24
for E in (15,31,63):
    hb=8*(E+1)*2+128
    for key,extra in ((f'E={E:2d} raw tail (Y 8b, UV 9b)',0),(f'E={E:2d} Rice(k per group) tail',4),(f'E={E:2d} class model + mantissa',8*10*2)):
        bits=res[key]+imgs*3*(hb+extra)*8
        print(f'{key:38s} + header {hb+extra:5d} B/plane: {bits/npx:7.4f} bpp  {100*(bits/base-1):+6.2f}%')

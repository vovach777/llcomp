import re,math,json,sys
from collections import defaultdict
src=open('q7lut_lut.h').read()
m=re.search(r'LUT2_G8\[2\]\[256\]\s*=\s*\{(.*?)\};',src,re.S)
nums=[int(x) for x in re.findall(r'\d+',m.group(1))]; LUT=[nums[:256],nums[256:512]]
def load(f):
    d=defaultdict(lambda: defaultdict(int))  # (img,t,key,lev)->z->c
    for l in open(f):
        i,k,key,lev,z,c=map(int,l.split()); d[(i,min(k,1),key,lev)][z]+=c
    return d
tr=load('train.txt'); te=load('test.txt')
def H(h):
    T=sum(h.values()); return -sum(c*math.log2(c/T) for c in h.values() if c),T
def cells(d,t,uselev):
    c=defaultdict(lambda: defaultdict(int))
    for (i,tt,key,lev),h in d.items():
        if tt!=t: continue
        kk=(key,lev) if uselev else key
        for z,n in h.items(): c[kk][z]+=n
    return c
def mean_abs(h):
    T=sum(h.values()); return sum(((z+1)>>1)*n for z,n in h.items())/T
def dp_groups(c,G=8):
    keys=sorted(c,key=lambda k:mean_abs(c[k])); n=len(keys)
    cost={}
    def seg(a,b):
        if (a,b) not in cost:
            h=defaultdict(int)
            for k in keys[a:b]:
                for z,v in c[k].items(): h[z]+=v
            cost[(a,b)]=H(h)[0]
        return cost[(a,b)]
    INF=1e30; best=[[INF]*(n+1) for _ in range(G+1)]; arg=[[0]*(n+1) for _ in range(G+1)]; best[0][0]=0
    for g in range(1,G+1):
        for b in range(1,n+1):
            for a in range(g-1,b):
                v=best[g-1][a]+seg(a,b)
                if v<best[g][b]: best[g][b]=v; arg[g][b]=a
    m={};b=n
    for g in range(G,0,-1):
        a=arg[g][b]
        for k in keys[a:b]: m[k]=g-1
        b=a
    return m
def evaluate(d,t,gmap,uselev,per_image=True):
    gh=defaultdict(lambda: defaultdict(int))
    for (i,tt,key,lev),h in d.items():
        if tt!=t: continue
        kk=(key,lev) if uselev else key
        g=gmap(kk)
        for z,n in h.items(): gh[(i,g)][z]+=n
    return gh
res={}
for t in (0,1):
    mA=lambda kk,t=t: LUT[t][kk[0]*3+kk[1]]
    mB_=dp_groups(cells(tr,t,True)); mB=lambda kk: mB_.get(kk,0)
    mC_=dp_groups(cells(tr,t,False)); mC=lambda kk: mC_.get(kk,0)
    for name,gm,ul in (('LUT2_G8 (с уровнем, 585 CLIC)',mA,True),('8 групп с уровнем (DP на 6 фото)',mB,True),('8 групп БЕЗ уровня (DP на 6 фото)',mC,False)):
        gh=evaluate(te,t,gm,ul)
        for img in (1,2):
            bits=sum(H(h)[0] for (i,g),h in gh.items() if i==img); T=sum(H(h)[1] for (i,g),h in gh.items() if i==img)
            res[(t,name,img)]=bits/T
        if name.startswith('8 групп БЕЗ'):
            out={}
            for img in (1,2):
                for g in (5,6,7):
                    h=gh[(img,g)];T=sum(h.values())
                    out['%d_%d'%(img,g)]=[round(100*h.get(z,0)/T,3) for z in range(128)]
                    out['%d_%d_share'%(img,g)]=round(100*T/sum(sum(hh.values()) for (i,gg),hh in gh.items() if i==img),1)
            json.dump(out,open('nolev_t%d.json'%t,'w'))
            print('t',t,'no-level groups keys->g:',sorted(mC_.items()))
nm={1:'доски',2:'вода'}
for t in (0,1):
  for img in (1,2):
    a=res[(t,'LUT2_G8 (с уровнем, 585 CLIC)',img)];b=res[(t,'8 групп с уровнем (DP на 6 фото)',img)];c=res[(t,'8 групп БЕЗ уровня (DP на 6 фото)',img)]
    print('%s %s: LUT2_G8 %.4f | DP с уровнем %.4f | DP без уровня %.4f  (без уровня vs с уровнем: %+.2f%%)'%('Y' if t==0 else 'UV',nm[img],a,b,c,100*(c/b-1)))

exec(open('grp.py').read().split('res={}')[0])
import json
st=load('straw.txt')
maps={}
for t in (0,1):
    mC_=dp_groups(cells(tr,t,False)); maps[t]={str(k):g for k,g in sorted(mC_.items())}
json.dump({'desc':'q7 no-level 8-group map: key=cls*7+qd\'+3 (LUT1 cls, flip as ctx_group), trained by DP on sorted mean|e| over 6 CLIC images (ales-krivec-15949, jason-briscoe-149782, veeterzy-82537, straw_L, straw_R, jeremy_R)','Y':maps[0],'UV':maps[1]},open('q7_nolevel_g8_map.json','w'),indent=0)
for t in (0,1):
    mA=lambda kk,t=t: LUT[t][kk[0]*3+kk[1]]
    mC=lambda kk,t=t: maps[t].get(str(kk),0)
    for name,gm,ul in (('lev',mA,True),('nolev',mC,False)):
        gh=evaluate(st,t,gm,ul)
        T=sum(sum(h.values()) for h in gh.values()); tb=0
        rows=[]
        for g in range(8):
            h=gh.get((1,g),{}); b,n=H(h) if h else (0,0); tb+=b
            rows.append((g,round(100*n/T,1),round(b/n,3) if n else 0))
        print(t,name,'total %.4f b/sym'%(tb/T),rows)

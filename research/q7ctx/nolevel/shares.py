exec(open('grp.py').read().split('res={}')[0])
import json
out={}
for t in (0,1):
    mA=lambda kk,t=t: LUT[t][kk[0]*3+kk[1]]
    mC_=dp_groups(cells(tr,t,False)); mC=lambda kk: mC_.get(kk,0)
    for name,gm,ul in (('lev',mA,True),('nolev',mC,False)):
        gh=evaluate(te,t,gm,ul)
        for img in (1,2):
            T=sum(sum(h.values()) for (i,g),h in gh.items() if i==img)
            sh=[];ma=[]
            for g in range(8):
                h=gh.get((img,g),{});n=sum(h.values())
                sh.append(round(100*n/T,1)); ma.append(round(sum(((z+1)>>1)*c for z,c in h.items())/n,2) if n else 0)
            out['%d_%s_%d'%(t,name,img)]=(sh,ma)
            print(t,name,img,sh,ma)
json.dump(out,open('shares.json','w'))

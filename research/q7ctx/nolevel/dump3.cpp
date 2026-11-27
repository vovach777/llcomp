#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <map>
#include "q7ctx_avx512.h"
#include "qwen.inc"
// per image, plane k, key84=(cls*7+qd'+3), level, z -> count
int main(int argc,char**argv){
  for(int i=1;i<argc;i++){
    FILE*fp=fopen(argv[i],"rb");int W,H,mx; if(fscanf(fp,"P6 %d %d %d",&W,&H,&mx)!=3) return 1; fgetc(fp);
    std::vector<uint8_t> rgb((size_t)W*H*3); if(fread(rgb.data(),1,rgb.size(),fp)!=rgb.size()) return 1; fclose(fp);
    size_t N=(size_t)W*H; std::vector<int> P[3]; for(int k=0;k<3;k++) P[k].resize(N);
    for(size_t j=0;j<N;j++){int R=rgb[3*j],G=rgb[3*j+1],B=rgb[3*j+2]; P[0][j]=(R+2*G+B)>>2; P[1][j]=B-G; P[2][j]=R-G;}
    for(int k=0;k<3;k++){ int t=k?1:0,nb=k?9:8; std::vector<int>Zu(W,0),Zc(W,0); std::map<long,long> h;
      int curkey=0,curlev=0;
      auto grp=[&](int t,int qa,int qb,int qd,int l){int sec=(3-qa)*7+(qb+3),v=LUT1[t][sec],cls=v>>1,flip=v&1; if(sec==Q7CTX_FLAT_SECTOR&&qd<0)flip=1; int qdp=flip?-qd:qd; curkey=cls*7+qdp+3; curlev=l; return 0;};
      for(int y=0;y<H;y++){ for(int x=0;x<W;x++){ Ctx C=context(P[k],Zu,W,x,y,t,grp); int e=wrapv(C.s*(P[k][(size_t)y*W+x]-C.c+C.f),nb), z=zz(e); Zc[x]=z; h[((long)curkey*3+curlev)*1024+z]++; } std::swap(Zu,Zc); }
      for(auto&kv:h) printf("%d %d %ld %ld %ld %ld\n",i,k,kv.first/1024/3,(kv.first/1024)%3,kv.first%1024,kv.second); }
  }
}

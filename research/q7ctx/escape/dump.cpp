#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include "../q7ctx_avx512.h"
#include "../bench/qwen.inc"
// histogram of z per (image, plane k, group) with the two-stage map; output: img k g z count
int main(int argc,char**argv){
  for(int i=1;i<argc;i++){
    FILE*fp=fopen(argv[i],"rb");int W,H,mx; if(fscanf(fp,"P6 %d %d %d",&W,&H,&mx)!=3) return 1; fgetc(fp);
    std::vector<uint8_t> rgb((size_t)W*H*3); if(fread(rgb.data(),1,rgb.size(),fp)!=rgb.size()) return 1; fclose(fp);
    size_t N=(size_t)W*H; std::vector<int> P[3]; for(int k=0;k<3;k++) P[k].resize(N);
    for(size_t j=0;j<N;j++){int R=rgb[3*j],G=rgb[3*j+1],B=rgb[3*j+2]; P[0][j]=(R+2*G+B)>>2; P[1][j]=B-G; P[2][j]=R-G;}
    for(int k=0;k<3;k++){ int t=k?1:0,nb=k?9:8; std::vector<int>Zu(W,0),Zc(W,0); static long h[8][512]; memset(h,0,sizeof h);
      auto grp=[](int t,int qa,int qb,int qd,int l){return ctx_group(t,qa,qb,qd,l);};
      for(int y=0;y<H;y++){ for(int x=0;x<W;x++){ Ctx C=context(P[k],Zu,W,x,y,t,grp); int e=wrapv(C.s*(P[k][(size_t)y*W+x]-C.c+C.f),nb), z=zz(e); Zc[x]=z; h[C.stream-t*8][z]++; } std::swap(Zu,Zc); }
      for(int g=0;g<8;g++) for(int z=0;z<512;z++) if(h[g][z]) printf("%d %d %d %d %ld\n",i,k,g,z,h[g][z]); }
  }
}

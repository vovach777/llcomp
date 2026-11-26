#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>
#include "../q7ctx_avx512.h"
namespace argon {
#include "argon.inc"
}
#include "vl.inc"
namespace avl {
using namespace argon;
#include "argon_vl.inc"
}
namespace g5 {
using argon::EDGE; using argon::VT;
#include "g512.inc"
}
namespace qw {
#include "qwen.inc"
}
static std::vector<uint8_t> readppm(const char*p,int&W,int&H){FILE*f=fopen(p,"rb");int mx;if(fscanf(f,"P6 %d %d %d",&W,&H,&mx)!=3)exit(1);fgetc(f);
 std::vector<uint8_t> v((size_t)W*H*3); if(fread(v.data(),1,v.size(),f)!=v.size())exit(1); fclose(f); return v;}
int main(int argc,char**argv){
  if(!argon::load_groups(argv[1])) return 1;
  int reps=atoi(argv[2]); double ta=0,tq=0,tv=0,tg=0; size_t px=0;
  for(int i=3;i<argc;i++){
    int W,H; auto rgb=readppm(argv[i],W,H); size_t N=(size_t)W*H; px+=N;
    std::vector<int16_t> P[3]; for(int k=0;k<3;k++) P[k].assign(N+64,0);
    for(size_t j=0;j<N;j++){int R=rgb[3*j],G=rgb[3*j+1],B=rgb[3*j+2];P[0][j]=(R+2*G+B)>>2;P[1][j]=B-G;P[2][j]=R-G;}
    std::vector<uint16_t> out((N+64)*3);
    double ba=1e9,bq=1e9,bv=1e9,bg=1e9;
    for(int r=0;r<reps;r++){
      auto t0=std::chrono::steady_clock::now();
      for(int k=0;k<3;k++) argon::encode_plane_avx2(P[k].data(),out.data()+k*(N+32),W,H,k);
      auto t1=std::chrono::steady_clock::now();
      for(int k=0;k<3;k++) qw::encode_plane_avx512(P[k].data(),out.data()+k*(N+32),W,H,k);
      auto t2=std::chrono::steady_clock::now();
      auto t3=std::chrono::steady_clock::now();
      for(int k=0;k<3;k++) avl::encode_plane_vl(P[k].data(),out.data()+k*(N+32),W,H,k);
      bv=std::min(bv,std::chrono::duration<double>(std::chrono::steady_clock::now()-t3).count());
      auto t4=std::chrono::steady_clock::now();
      for(int k=0;k<3;k++) g5::encode_plane_g512(P[k].data(),out.data()+k*(N+32),W,H,k);
      bg=std::min(bg,std::chrono::duration<double>(std::chrono::steady_clock::now()-t4).count());
      ba=std::min(ba,std::chrono::duration<double>(t1-t0).count()); bq=std::min(bq,std::chrono::duration<double>(t2-t1).count());
    }
    ta+=ba; tq+=bq; tv+=bv; tg+=bg;
  }
  printf("16-lane two-stage (VL) %.3f ns/px | 32-lane gather %.3f ns/px | ",tv*1e9/px,tg*1e9/px);
  printf("pixels %zu  argon AVX2 gather %.3f ns/px   qwen AVX-512 two-stage %.3f ns/px   speedup x%.2f\n",px,ta*1e9/px,tq*1e9/px,ta/tq);
}

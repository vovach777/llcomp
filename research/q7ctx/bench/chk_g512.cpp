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
int main(int argc,char**argv){ argon::load_groups(argv[1]); size_t bad=0;
  for(int i=2;i<argc;i++){int W,H; auto rgb=readppm(argv[i],W,H); size_t N=(size_t)W*H;
    std::vector<int16_t> P[3]; for(int k=0;k<3;k++) P[k].assign(N+64,0);
    for(size_t j=0;j<N;j++){int R=rgb[3*j],G=rgb[3*j+1],B=rgb[3*j+2];P[0][j]=(R+2*G+B)>>2;P[1][j]=B-G;P[2][j]=R-G;}
    std::vector<uint16_t> a((N+64)*3),b((N+64)*3);
    for(int k=0;k<3;k++){argon::encode_plane_avx2(P[k].data(),a.data()+k*(N+32),W,H,k); g5::encode_plane_g512(P[k].data(),b.data()+k*(N+32),W,H,k);
      for(size_t j=0;j<N;j++) bad+=a[k*(N+32)+j]!=b[k*(N+32)+j];}}
  printf("32-lane gather vs argon 16-lane gather: %zu mismatching symbols\n",bad); }

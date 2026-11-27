// xf16 vs reference int32 transform: bit-exactness and speed (RCT + all 5/3 levels, forward and inverse)
#define PYR53_NO_MAIN
#include "pyr53.cpp"
#ifdef XF16_HLC_RCT
#include "palic-1/rgb.hpp"          // -I plt2
// rct_row / irct_row / SHUF from plt2/hlc/hlc.cpp
static void rct_row(const uint8_t* rgb, int w, int16_t* v, int16_t* u, int16_t* y) {
    if (w < 16) { for (int x = 0; x < w; ++x) { int R = rgb[3 * x], G = rgb[3 * x + 1], B = rgb[3 * x + 2]; v[x] = int16_t(R - G); u[x] = int16_t(B - G); y[x] = int16_t(G + ((R - G + B - G) >> 2)); } return; }
    for (int x = 0; x < w; x += 16) { int xs = std::min(x, w - 16); conv::convert_to_plannar_line_8to16_48(rgb + 3 * xs, v + xs, u + xs, y + xs); }
}
alignas(16) static uint8_t SHUF[3][3][16];
static void init_shuf() { for (int o = 0; o < 3; ++o) for (int c = 0; c < 3; ++c) for (int i = 0; i < 16; ++i) { int j = 16 * o + i; SHUF[o][c][i] = j % 3 == c ? uint8_t(j / 3) : 0x80; } }
static inline void irct16(const int16_t* v, const int16_t* u, const int16_t* y, uint8_t* out) {
    __m128i v0 = _mm_loadu_si128((const __m128i*)v), v1 = _mm_loadu_si128((const __m128i*)(v + 8));
    __m128i u0 = _mm_loadu_si128((const __m128i*)u), u1 = _mm_loadu_si128((const __m128i*)(u + 8));
    __m128i y0 = _mm_loadu_si128((const __m128i*)y), y1 = _mm_loadu_si128((const __m128i*)(y + 8));
    __m128i g0 = _mm_sub_epi16(y0, _mm_srai_epi16(_mm_add_epi16(u0, v0), 2)), g1 = _mm_sub_epi16(y1, _mm_srai_epi16(_mm_add_epi16(u1, v1), 2));
    const __m128i ff = _mm_set1_epi16(255);
    __m128i R8 = _mm_packus_epi16(_mm_and_si128(_mm_add_epi16(v0, g0), ff), _mm_and_si128(_mm_add_epi16(v1, g1), ff));
    __m128i G8 = _mm_packus_epi16(_mm_and_si128(g0, ff), _mm_and_si128(g1, ff));
    __m128i B8 = _mm_packus_epi16(_mm_and_si128(_mm_add_epi16(u0, g0), ff), _mm_and_si128(_mm_add_epi16(u1, g1), ff));
    for (int o = 0; o < 3; ++o)
        _mm_storeu_si128((__m128i*)(out + 16 * o), _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(R8, _mm_load_si128((const __m128i*)SHUF[o][0])),
                                                                             _mm_shuffle_epi8(G8, _mm_load_si128((const __m128i*)SHUF[o][1]))),
                                                                _mm_shuffle_epi8(B8, _mm_load_si128((const __m128i*)SHUF[o][2]))));
}
static void irct_row(const int16_t* v, const int16_t* u, const int16_t* y, int w, uint8_t* rgb) {
    if (w < 16) { for (int x = 0; x < w; ++x) { int g = y[x] - ((u[x] + v[x]) >> 2); rgb[3 * x] = uint8_t(v[x] + g); rgb[3 * x + 1] = uint8_t(g); rgb[3 * x + 2] = uint8_t(u[x] + g); } return; }
    for (int x = 0; x < w; x += 16) { int xs = std::min(x, w - 16); irct16(v + xs, u + xs, y + xs, rgb + 3 * xs); }
}
#endif
#include "xf16.h"
int main(int argc,char**argv){
  for(int a=1;a<argc;a++){
    FILE*fp=fopen(argv[a],"rb"); int W,H,mx; if(!fp||fscanf(fp,"P6 %d %d %d",&W,&H,&mx)!=3) continue; fgetc(fp);
    std::vector<uint8_t> rgb((size_t)W*H*3),out(rgb.size()); if(fread(rgb.data(),1,rgb.size(),fp)!=rgb.size()) return 1; fclose(fp);
    Ctx c=levels(W,H); size_t N=(size_t)W*H;
#ifdef XF16_HLC_RCT
    init_shuf();
#endif
    double brc=1e9;
    // reference
    std::vector<Plane> ref(3,Plane(N)); std::vector<int32_t> tmp;
    for(size_t i=0;i<N;i++){ int R=rgb[3*i],G=rgb[3*i+1],B=rgb[3*i+2]; ref[0][i]=(R+2*G+B)>>2; ref[1][i]=B-G; ref[2][i]=R-G; }
    for(auto&P:ref) for(int l=0;l<c.L;l++) fwd2(P.data(),W,c.lw[l],c.lh[l],tmp);
    std::vector<std::vector<int16_t>> p(3,std::vector<int16_t>(N)); xf16::Work wk;
    double bf=1e9,bi=1e9,bfi=1e9,bii=1e9;
    { // in-place layout: exactness via Mallat mapping, round trip, speed
      std::vector<std::vector<int16_t>> q(3,std::vector<int16_t>(N)); bool same=true, rt=true;
      for(int r=0;r<9;r++){ double t0=now(); xf16::rct(rgb.data(),N,q[0].data(),q[1].data(),q[2].data());
        for(auto&P:q) for(int l=0;l<c.L;l++) xf16::fwd2_ip(P.data(),(size_t)W<<l,c.lw[l],c.lh[l],wk);
        double t1=now();
        if(r==0) for(int k=0;k<3&&same;k++) for(int y=0;y<H&&same;y++) for(int x=0;x<W;x++) if(q[k][xf16::mallat_row(y,x,c.lw,c.lh,c.L)*W+x]!=ref[k][(size_t)y*W+x]){ same=false; break; }
        double t2=now(); for(auto&P:q) for(int l=c.L-1;l>=0;l--) xf16::inv2_ip(P.data(),(size_t)W<<l,c.lw[l],c.lh[l],wk);
        xf16::irct(q[0].data(),q[1].data(),q[2].data(),N,out.data()); double t3=now();
        if(r==0) rt=out==rgb; bfi=std::min(bfi,t1-t0); bii=std::min(bii,t3-t2); }
      printf("  in-place: exact vs reference %s, roundtrip %d | вперёд %.1f ms = %.0f MP/s | назад %.1f ms = %.0f MP/s\n",same?"yes":"NO",rt,bfi*1e3,N/1e6/bfi,bii*1e3,N/1e6/bii);
    }
    for(int r=0;r<9;r++){
      double t0=now();
      xf16::rct(rgb.data(),N,p[0].data(),p[1].data(),p[2].data()); brc=std::min(brc,now()-t0);
      for(auto&P:p) for(int l=0;l<c.L;l++) xf16::fwd2(P.data(),W,c.lw[l],c.lh[l],wk);
      double t1=now();
      if(r==0){ bool same=true; for(int k=0;k<3;k++) for(size_t i=0;i<N;i++) if(p[k][i]!=ref[k][i]){ same=false; break; } printf("  bit-exact vs int32 reference: %s\n",same?"yes":"NO"); }
      for(auto&P:p) for(int l=c.L-1;l>=0;l--) xf16::inv2(P.data(),W,c.lw[l],c.lh[l],wk);
      xf16::irct(p[0].data(),p[1].data(),p[2].data(),N,out.data());
      double t2=now();
      bf=std::min(bf,t1-t0); bi=std::min(bi,t2-t1);
    }
    double mp=N/1e6;
    printf("%-22s %dx%d L=%d roundtrip=%d RCT %.2f ms | вперёд %.1f ms = %.0f MP/s (%.0f MB/s) | назад %.1f ms = %.0f MP/s (%.0f MB/s)\n",
      strrchr(argv[a],'/')?strrchr(argv[a],'/')+1:argv[a],W,H,c.L,out==rgb,brc*1e3,bf*1e3,mp/bf,3*mp/bf,bi*1e3,mp/bi,3*mp/bi);
  }
}

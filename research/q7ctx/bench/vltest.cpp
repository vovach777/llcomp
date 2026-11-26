#include <immintrin.h>
#include <cstdio>
#include <cstdint>
#include "../q7lut_lut.h"
#include "vl.inc"
int main(){ size_t bad=0,n=0,badfold=0;
 for(int t=0;t<2;t++){
  for(int s=0;s<49;s++){ int m=s<48-s?s:48-s, v=LUT1_FOLD[t][m]; int cls=v>>1, fl=(v&1)^(s>24);
    if(s!=24 && (cls!=(LUT1[t][s]>>1) || fl!=(LUT1[t][s]&1))) badfold++; if(s==24 && LUT1_FOLD[t][24]!=LUT1[t][24]) badfold++; }
  for(int i=0;i<1029;i+=16){ int16_t sec[16]={0},qd[16]={0},lv[16]={0}; int m=1029-i<16?1029-i:16;
    for(int j=0;j<m;j++){int c=i+j; sec[j]=c/21; qd[j]=(c/3)%7-3; lv[j]=c%3;}
    __m256i g=q7ctx_group_vl(_mm256_loadu_si256((__m256i*)sec),_mm256_loadu_si256((__m256i*)qd),_mm256_loadu_si256((__m256i*)lv),t);
    uint16_t o[16]; _mm256_storeu_si256((__m256i*)o,g);
    for(int j=0;j<m;j++){n++; if(o[j]!=GOLDEN_G8[t][i+j]) bad++;} } }
 printf("LUT1_FOLD vs LUT1: %zu bad;  VL kernel vs GOLDEN_G8: %zu / %zu bad\n",badfold,bad,n); return bad||badfold; }

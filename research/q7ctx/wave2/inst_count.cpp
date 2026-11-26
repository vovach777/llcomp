#include "wave_dec.h"
#define MK(name,K,MAP,STREAM) \
__attribute__((noinline)) void name(int16_t**o,int W,int H,int*k,const LayoutC**lc,const LayoutA**la,const LayoutB**lb){ \
    wave_decode<K,MAP,STREAM,1,3>(o,W,H,k,lc,la,lb); }
MK(f_C,K512,0,0)
MK(f_A,K512,0,1)
MK(f_D1,K512,0,3)
MK(f_D2,K512,0,4)
MK(f_D2r,K512,0,5)
int main(){ wave_load_old(""); wave_init_tab(); wave_init_tabr(); return 0; }

#include "wave_dec.h"
#define MK(name,K,MAP,STREAM,ABL,OPT) \
__attribute__((noinline)) void name(int16_t**o,int W,int H,int*k,const LayoutC**lc,const LayoutA**la,const LayoutB**lb,const RansSrc**rs){ \
    wave_decode<K,MAP,STREAM,1,3,ABL,OPT>(o,W,H,k,lc,la,lb,rs); }
MK(f_C,K512,0,0,0,0)
MK(f_D2,K512,0,4,0,0)
MK(f_D3,K512,0,6,0,0)
MK(f_D3skip,K512,0,6,0,1)
MK(f_D3noesc,K512,0,6,3,0)
MK(f_D3symload,K512,0,6,4,0)
int main(){ wave_load_old(""); wave_init_tab(); return 0; }

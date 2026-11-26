// 32x32 / 16x16 word transposes for the wavefront output block.
// scr[j*N+i] = value of lane i at step T0+j  ->  row i = pixels x = T0-2i+j (contiguous).
static inline void transpose32(const int16_t* scr, __m512i o[32]){
    __m512i r[32],a[32],b[32],c[32];
    for(int j=0;j<32;j++) r[j]=_mm512_loadu_si512(scr+(size_t)j*32);
    for(int i=0;i<16;i++){
        a[2*i]  =_mm512_unpacklo_epi16(r[2*i],r[2*i+1]);
        a[2*i+1]=_mm512_unpackhi_epi16(r[2*i],r[2*i+1]);
    }
    for(int i=0;i<8;i++){
        b[4*i+0]=_mm512_unpacklo_epi32(a[4*i+0],a[4*i+2]);
        b[4*i+1]=_mm512_unpackhi_epi32(a[4*i+0],a[4*i+2]);
        b[4*i+2]=_mm512_unpacklo_epi32(a[4*i+1],a[4*i+3]);
        b[4*i+3]=_mm512_unpackhi_epi32(a[4*i+1],a[4*i+3]);
    }
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        c[8*i+2*j]  =_mm512_unpacklo_epi64(b[8*i+j],b[8*i+4+j]);
        c[8*i+2*j+1]=_mm512_unpackhi_epi64(b[8*i+j],b[8*i+4+j]);
    }
    // c[8i+m] lane L = column 8L+m, rows 8i..8i+7
#define T32L(L) for(int m=0;m<8;m++){ \
        __m512i u0=_mm512_shuffle_i32x4(c[m],c[8+m],(L)*0x55); \
        __m512i u1=_mm512_shuffle_i32x4(c[16+m],c[24+m],(L)*0x55); \
        o[8*(L)+m]=_mm512_shuffle_i32x4(u0,u1,0x88); \
    }
    T32L(0) T32L(1) T32L(2) T32L(3)
#undef T32L
}
static inline void transpose16(const int16_t* scr, __m256i o[16]){
    __m256i r[16],a[16],b[16];
    for(int j=0;j<16;j++) r[j]=_mm256_loadu_si256((const __m256i*)(scr+(size_t)j*16));
    for(int i=0;i<8;i++){
        a[2*i]  =_mm256_unpacklo_epi16(r[2*i],r[2*i+1]);
        a[2*i+1]=_mm256_unpackhi_epi16(r[2*i],r[2*i+1]);
    }
    for(int i=0;i<4;i++){
        b[4*i+0]=_mm256_unpacklo_epi32(a[4*i+0],a[4*i+2]);
        b[4*i+1]=_mm256_unpackhi_epi32(a[4*i+0],a[4*i+2]);
        b[4*i+2]=_mm256_unpacklo_epi32(a[4*i+1],a[4*i+3]);
        b[4*i+3]=_mm256_unpackhi_epi32(a[4*i+1],a[4*i+3]);
    }
    const __m256i ie=_mm256_setr_epi64x(0,2,4,6), io=_mm256_setr_epi64x(1,3,5,7);
#define T16L(L) for(int j=0;j<4;j++){ \
        __m256i p=_mm256_shuffle_i64x2(b[j],b[4+j],(L)|((L)<<1)); \
        __m256i q=_mm256_shuffle_i64x2(b[8+j],b[12+j],(L)|((L)<<1)); \
        o[8*(L)+2*j]  =_mm256_permutex2var_epi64(p,ie,q); \
        o[8*(L)+2*j+1]=_mm256_permutex2var_epi64(p,io,q); \
    }
    T16L(0) T16L(1)
#undef T16L
}

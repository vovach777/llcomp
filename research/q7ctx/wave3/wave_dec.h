// wave_dec.h - wavefront (skewed) HLC5 q7ctx decoder prototype.
// Needs AVX-512 BW + VBMI + VL + CD + VPOPCNTDQ (Xeon Ice Lake+/SPR+, Zen4+).
//
// Scheme: lane i = row y0+i of a band, skew t = x + 2*i, at step T lane i decodes x = T-2i.
//   a=(x-1,y)   = X1[i]     (step T-1, same lane)
//   d=(x+1,y-1) = X1[i-1]   (step T-1, previous lane)
//   b=(x,y-1)   = X2[i-1]   (step T-2, previous lane)
//   c=(x-1,y-1) = X3[i-1]   (step T-3, previous lane)
//   zl,zc,zr    = Z3[i-1], Z2[i-1], Z1[i-1]
// Lane 0's "row above" comes from the previous band's last row, injected as the memory
// operand of the same vpermi2w that does the lane shift (1 instruction, no extra blend).
#pragma once
#include <immintrin.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
#include "../q7ctx_avx512.h"
#include "rans_model.h"

static const int W_EDGE[2][3] = {{1,3,10},{1,3,7}};
static const int W_VT[2][2]   = {{8,32},{3,8}};
alignas(64) static uint8_t W_GOLD[2][1032];

static bool wave_load_old(const char* path){
    FILE* fp=fopen(path,"r"); if(!fp) return false;
    char line[512]; int n[2]={0,0};
    if(!fgets(line,sizeof line,fp)){fclose(fp);return false;}
    while(fgets(line,sizeof line,fp)){
        char pl[8]; int t1,t2,g,sec,dc,lv,gr; long sm;
        if(sscanf(line,"%7[^,],%d,%d,%d,%d,%d,%d,%d,%ld",pl,&t1,&t2,&g,&sec,&dc,&lv,&gr,&sm)!=9) continue;
        if(g!=8) continue;
        int t = pl[0]=='Y'?0:1;
        W_GOLD[t][((sec-1)*7+dc)*3+lv]=(uint8_t)gr; n[t]++;
    }
    fclose(fp); return n[0]==1029 && n[1]==1029;
}

// ---------------- vector traits: 32 lanes (zmm) and 16 lanes (ymm, AVX512VL) ----------------
struct K512 {
    using V=__m512i; using M=__mmask32; using H=__m512i; using MH=__mmask16;
    static const int N=32;
    static inline V zero(){return _mm512_setzero_si512();}
    static inline V set1(int v){return _mm512_set1_epi16((short)v);}
    static inline V loadu(const void*p){return _mm512_loadu_si512(p);}
    static inline void storeu(void*p,V v){_mm512_storeu_si512(p,v);}
    static inline V add(V a,V b){return _mm512_add_epi16(a,b);}
    static inline V sub(V a,V b){return _mm512_sub_epi16(a,b);}
    static inline V vmin(V a,V b){return _mm512_min_epi16(a,b);}
    static inline V vmax(V a,V b){return _mm512_max_epi16(a,b);}
    static inline V abs16(V a){return _mm512_abs_epi16(a);}
    static inline V slli(V a,int i){return _mm512_slli_epi16(a,i);}
    static inline V srai(V a,int i){return _mm512_srai_epi16(a,i);}
    static inline V srli(V a,int i){return _mm512_srli_epi16(a,i);}
    static inline V and_(V a,V b){return _mm512_and_si512(a,b);}
    static inline V or_(V a,V b){return _mm512_or_si512(a,b);}
    static inline V xor_(V a,V b){return _mm512_xor_si512(a,b);}
    static inline M gt(V a,V b){return _mm512_cmpgt_epi16_mask(a,b);}
    static inline M lt(V a,V b){return _mm512_cmplt_epi16_mask(a,b);}
    static inline M eq(V a,V b){return _mm512_cmpeq_epi16_mask(a,b);}
    static inline M test(V a,V b){return _mm512_test_epi16_mask(a,b);}
    static inline V madd(V s,M m,V a,V b){return _mm512_mask_add_epi16(s,m,a,b);}
    static inline V msub(V s,M m,V a,V b){return _mm512_mask_sub_epi16(s,m,a,b);}
    static inline V mblend(M m,V a,V b){return _mm512_mask_blend_epi16(m,a,b);}
    static inline V lanes2(){alignas(64) static const int16_t a[32]={0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,
                                                      32,34,36,38,40,42,44,46,48,50,52,54,56,58,60,62};return loadu(a);}
    static inline V shiftmem(V x,const void* mem){
        alignas(64) static const int16_t ii[32]={31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,
                                      47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62};
        const V idx=loadu(ii);
        return _mm512_mask_permutex2var_epi16(loadu(mem),(__mmask32)0xFFFFFFFEu,idx,x);
    }
    static inline V scatter_idx(V v){return v;} // unused
    static inline void store_px(int16_t* base,M act,M notlast,V idx32_lo,V idx32_hi,V val,V vlo,V vhi){
        // 32-bit scatter, scale 2: writes pixel x and x+1 of the lane's own row.
        // x=W-1 lanes are excluded (would clobber the next row) and fixed up scalar-wise.
        _mm512_mask_i32scatter_epi32(base,(MH)(act&notlast&0xFFFF),idx32_lo,vlo,2);
        _mm512_mask_i32scatter_epi32(base,(MH)((act&notlast)>>16),idx32_hi,vhi,2);
    }
    // half-vector (dword) helpers
    static inline H hzero(){return _mm512_setzero_si512();}
    static inline H hset1(int v){return _mm512_set1_epi32(v);}
    static inline H wlo(V v){return _mm512_cvtepu16_epi32(_mm512_castsi512_si256(v));}
    static inline H whi(V v){return _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(v,1));}
    static inline MH mlo(M m){return (MH)(m&0xFFFF);}
    static inline MH mhi(M m){return (MH)(m>>16);}
    static inline H hadd(H a,H b){return _mm512_add_epi32(a,b);}
    static inline H hand(H a,H b){return _mm512_and_si512(a,b);}
    static inline MH heq0(H a){return _mm512_cmpeq_epi32_mask(a,hzero());}
    static inline MH heq(H a,H b){return _mm512_cmpeq_epi32_mask(a,b);}
    static inline H hsel(H s,MH m,H v){return _mm512_mask_mov_epi32(s,m,v);}
    static inline H haddm(H s,MH m,H v){return _mm512_mask_add_epi32(s,m,s,v);}
    static inline H hrev(H a){const H i=_mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
        return _mm512_permutexvar_epi32(i,a);}
    static inline H hconflict(H a){return _mm512_conflict_epi32(a);}
    static inline H hpopcnt(H a){return _mm512_popcnt_epi32(a);}
    static inline H gatherH(MH m,H idx,const void* base,int sc){return _mm512_mask_i32gather_epi32(hzero(),m,idx,base,sc);}
    static inline void scatterH(void* base,MH m,H idx,H v,int sc){_mm512_mask_i32scatter_epi32(base,m,idx,v,sc);}
    static inline V pack(H lo,H hi){
        return _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(lo)),_mm512_cvtepi32_epi16(hi),1);
    }
    static inline V perm2w(V a,V idx,V b){return _mm512_permutex2var_epi16(a,idx,b);}
    static inline V group(V sec,V qd,V lv,int t){return q7ctx_group_avx512(sec,qd,lv,t);}
    static inline V gather_group(V key,int t){
        H lo=_mm512_and_si512(_mm512_mask_i32gather_epi32(hzero(),(__mmask16)0xFFFF,wlo(key),W_GOLD[t],1),hset1(0xFF));
        H hi=_mm512_and_si512(_mm512_mask_i32gather_epi32(hzero(),(__mmask16)0xFFFF,whi(key),W_GOLD[t],1),hset1(0xFF));
        return pack(lo,hi);
    }
    static inline V mullo(V a,V b){return _mm512_mullo_epi16(a,b);}
    // ---- word-rANS helpers (dword halves) ----
    static inline H hmullo(H a,H b){return _mm512_mullo_epi32(a,b);}
    static inline H hsrli(H a,int i){return _mm512_srli_epi32(a,i);}
    static inline H hsrlv(H a,H n){return _mm512_srlv_epi32(a,n);}
    static inline H hslli(H a,int i){return _mm512_slli_epi32(a,i);}
    static inline H hor(H a,H b){return _mm512_or_si512(a,b);}
    static inline H hsub(H a,H b){return _mm512_sub_epi32(a,b);}
    static inline MH hltu(H a,H b){return _mm512_cmplt_epu32_mask(a,b);}
    static inline H hselv(H s,MH m,H v){return _mm512_mask_mov_epi32(s,m,v);}
    // contiguous words for the set lanes, in lane order
    static inline H expandw(const uint16_t* p,MH m){
        return _mm512_cvtepu16_epi32(_mm512_castsi512_si256(_mm512_maskz_expandloadu_epi16(m,p)));
    }
};

struct K256 {
    using V=__m256i; using M=__mmask16; using H=__m256i; using MH=__mmask8;
    static const int N=16;
    static inline V zero(){return _mm256_setzero_si256();}
    static inline V set1(int v){return _mm256_set1_epi16((short)v);}
    static inline V loadu(const void*p){return _mm256_loadu_si256((const __m256i*)p);}
    static inline void storeu(void*p,V v){_mm256_storeu_si256((__m256i*)p,v);}
    static inline V add(V a,V b){return _mm256_add_epi16(a,b);}
    static inline V sub(V a,V b){return _mm256_sub_epi16(a,b);}
    static inline V vmin(V a,V b){return _mm256_min_epi16(a,b);}
    static inline V vmax(V a,V b){return _mm256_max_epi16(a,b);}
    static inline V abs16(V a){return _mm256_abs_epi16(a);}
    static inline V slli(V a,int i){return _mm256_slli_epi16(a,i);}
    static inline V srai(V a,int i){return _mm256_srai_epi16(a,i);}
    static inline V srli(V a,int i){return _mm256_srli_epi16(a,i);}
    static inline V and_(V a,V b){return _mm256_and_si256(a,b);}
    static inline V or_(V a,V b){return _mm256_or_si256(a,b);}
    static inline V xor_(V a,V b){return _mm256_xor_si256(a,b);}
    static inline M gt(V a,V b){return _mm256_cmpgt_epi16_mask(a,b);}
    static inline M lt(V a,V b){return _mm256_cmplt_epi16_mask(a,b);}
    static inline M eq(V a,V b){return _mm256_cmpeq_epi16_mask(a,b);}
    static inline M test(V a,V b){return _mm256_test_epi16_mask(a,b);}
    static inline V madd(V s,M m,V a,V b){return _mm256_mask_add_epi16(s,m,a,b);}
    static inline V msub(V s,M m,V a,V b){return _mm256_mask_sub_epi16(s,m,a,b);}
    static inline V mblend(M m,V a,V b){return _mm256_mask_blend_epi16(m,a,b);}
    static inline V lanes2(){return _mm256_setr_epi16(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);}
    static inline V shiftmem(V x,const void* mem){
        const V idx=_mm256_setr_epi16(15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30);
        return _mm256_mask_permutex2var_epi16(loadu(mem),(__mmask16)0xFFFEu,idx,x);
    }
    static inline void store_px(int16_t* base,M act,M notlast,V lo,V hi,V val,V vlo,V vhi){
        _mm256_mask_i32scatter_epi32(base,(MH)(act&notlast&0xFF),lo,vlo,2);
        _mm256_mask_i32scatter_epi32(base,(MH)((act&notlast)>>8),hi,vhi,2);
    }
    static inline H hzero(){return _mm256_setzero_si256();}
    static inline H hset1(int v){return _mm256_set1_epi32(v);}
    static inline H wlo(V v){return _mm256_cvtepu16_epi32(_mm256_castsi256_si128(v));}
    static inline H whi(V v){return _mm256_cvtepu16_epi32(_mm256_extracti128_si256(v,1));}
    static inline MH mlo(M m){return (MH)(m&0xFF);}
    static inline MH mhi(M m){return (MH)(m>>8);}
    static inline H hadd(H a,H b){return _mm256_add_epi32(a,b);}
    static inline H hand(H a,H b){return _mm256_and_si256(a,b);}
    static inline MH heq0(H a){return _mm256_cmpeq_epi32_mask(a,hzero());}
    static inline MH heq(H a,H b){return _mm256_cmpeq_epi32_mask(a,b);}
    static inline H hsel(H s,MH m,H v){return _mm256_mask_mov_epi32(s,m,v);}
    static inline H haddm(H s,MH m,H v){return _mm256_mask_add_epi32(s,m,s,v);}
    static inline H hrev(H a){const H i=_mm256_setr_epi32(7,6,5,4,3,2,1,0);return _mm256_permutexvar_epi32(i,a);}
    static inline H hconflict(H a){return _mm256_conflict_epi32(a);}
    static inline H hpopcnt(H a){return _mm256_popcnt_epi32(a);}
    static inline H gatherH(MH m,H idx,const void* base,int sc){return _mm256_mmask_i32gather_epi32(hzero(),m,idx,base,sc);}
    static inline void scatterH(void* base,MH m,H idx,H v,int sc){_mm256_mask_i32scatter_epi32(base,m,idx,v,sc);}
    static inline V pack(H lo,H hi){
        return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm256_cvtepi32_epi16(lo)),_mm256_cvtepi32_epi16(hi),1);
    }
    static inline V perm2w(V a,V idx,V b){return _mm256_permutex2var_epi16(a,idx,b);}
    static inline V group(V sec,V qd,V lv,int t);
    static inline V gather_group(V key,int t){
        H lo=_mm256_and_si256(_mm256_mmask_i32gather_epi32(hzero(),(__mmask8)0xFF,wlo(key),W_GOLD[t],1),hset1(0xFF));
        H hi=_mm256_and_si256(_mm256_mmask_i32gather_epi32(hzero(),(__mmask8)0xFF,whi(key),W_GOLD[t],1),hset1(0xFF));
        return pack(lo,hi);
    }
    static inline V mullo(V a,V b){return _mm256_mullo_epi16(a,b);}
};

alignas(32) static const uint8_t W_LUT1_FOLD[2][32] = {
  { 18,12,20,20,20,20,22,12,14,16,16,16,16,6,6,8,10,2,10,4,6,7,5,3,0, 0,0,0,0,0,0,0 },
  { 22, 8, 8, 6, 6,20,22, 8,18,10, 4, 4,18,20,8,10,12,14,16,4,6,7,5,3,0, 0,0,0,0,0,0,0 },
};
inline __m256i K256::group(V sec,V qd,V lv,int t){
    const V z=zero(), ff=set1(0xFF), one=set1(1);
    V mir=vmin(sec,sub(set1(48),sec));
    M hi=gt(sec,set1(24));
    V v=and_(_mm256_permutexvar_epi8(mir,_mm256_load_si256((const __m256i*)W_LUT1_FOLD[t])),ff);
    M fl=test(v,one)^hi;
    fl |= eq(sec,set1(Q7CTX_FLAT_SECTOR)) & lt(qd,z);
    V cls=srli(v,1);
    V qdp=msub(qd,fl,z,qd);
    V k=add(sub(slli(cls,3),cls),add(qdp,set1(3)));
    k=add(add(k,k),k); k=add(k,lv);
    const uint8_t* T=LUT2_G8[t];
    #define LD(i) _mm256_load_si256((const __m256i*)(T+32*(i)))
    V p0=_mm256_permutex2var_epi8(LD(0),k,LD(1)), p1=_mm256_permutex2var_epi8(LD(2),k,LD(3));
    V p2=_mm256_permutex2var_epi8(LD(4),k,LD(5)), p3=_mm256_permutex2var_epi8(LD(6),k,LD(7));
    #undef LD
    M b6=test(k,set1(64)), b7=test(k,set1(128));
    return and_(mblend(b7,mblend(b6,p0,p1),mblend(b6,p2,p3)),ff);
}

// ---------------- raster encoder (layout generation, never inside the timed loop) ----------------
template<int MAP>
static void wave_encode_raster(const int16_t*__restrict P,uint16_t*__restrict out,int W,int H,int k){
    const int t=k?1:0, sw=k?7:8;
    using K=K512; using V=K::V;
    const V e0=K::set1(W_EDGE[t][0]-1),e1=K::set1(W_EDGE[t][1]-1),e2=K::set1(W_EDGE[t][2]-1);
    const V vt0=K::set1(W_VT[t][0]-1),vt1=K::set1(W_VT[t][1]-1);
    const V three=K::set1(3),one=K::set1(1),zero=K::zero(),base=K::set1(t*8);
    auto q7s=[&](V g){
        V a=K::abs16(g),q=zero;
        q=K::madd(q,K::gt(a,e0),q,one);
        q=K::madd(q,K::gt(a,e1),q,one);
        q=K::madd(q,K::gt(a,e2),q,one);
        return K::msub(q,K::lt(g,zero),zero,q);
    };
    auto sgnv=[&](V g){
        V s=zero;
        s=K::madd(s,K::gt(g,zero),s,one);
        return K::msub(s,K::lt(g,zero),s,one);   // s-1 where g<0 (was 0-s: gave 0 instead of -1)
    };
    const int stride=((W+160)+31)&~31;
    std::vector<int16_t> bPu(stride,0),bPc(stride,0);
    std::vector<uint16_t> bZu(stride,0),bZc(stride,0);
    int16_t*Pu=bPu.data()+64,*Pc=bPc.data()+64; uint16_t*Zu=bZu.data()+64,*Zc=bZc.data()+64;
    for(int y=0;y<H;y++){
        std::memcpy(Pc,P+(size_t)y*W,W*sizeof(int16_t));
        if(y==0){std::memset(Pu-1,0,(W+2)*sizeof(int16_t));Pc[-1]=0;std::memset(Zu-1,0,(W+2)*sizeof(uint16_t));}
        else{Pc[-1]=Pu[0];Pu[-1]=Pu[0];Pu[W]=Pu[W-1];Zu[-1]=0;Zu[W]=0;}
        uint16_t*orow=out+(size_t)y*W;
        for(int x=0;x<W;x+=32){
            V vx=K::loadu(Pc+x),va=K::loadu(Pc+x-1);
            V vb=K::loadu(Pu+x),vc=K::loadu(Pu+x-1),vd=K::loadu(Pu+x+1);
            V ga=K::sub(vc,va),gb=K::sub(vc,vb),gd=K::sub(vd,vb);
            V qa=q7s(ga),qb=q7s(gb),qd=q7s(gd);
            V t3=K::sub(three,qa);
            V sec=K::add(K::sub(K::slli(t3,3),t3),K::add(qb,three));
            V zl=K::loadu(Zu+x-1),zc=K::loadu(Zu+x),zr=K::loadu(Zu+x+1);
            V vv=K::vmax(K::vmax(zl,zc),zr);
            V lv=zero;
            lv=K::madd(lv,K::gt(vv,vt0),lv,one);
            lv=K::madd(lv,K::gt(vv,vt1),lv,one);
            V grp;
            if(MAP==0) grp=K::group(sec,qd,lv,t);
            else{
                V key=K::add(K::mullo(K::add(K::mullo(sec,K::set1(7)),K::add(qd,three)),three),lv);
                grp=K::gather_group(key,t);
            }
            V stream=K::add(base,grp);
            V lo=K::vmin(ga,gb),hi=K::vmax(ga,gb);
            V f=K::vmin(K::vmax(K::add(ga,gb),lo),hi);
            V comb=K::add(K::add(K::slli(sgnv(ga),2),K::slli(sgnv(gb),1)),one);
            V diff=K::add(K::sub(vx,vc),f);
            V sd=K::msub(diff,K::lt(comb,zero),zero,diff);
            V ve=K::srai(K::slli(sd,sw),sw);
            V vz=K::xor_(K::slli(ve,1),K::srai(ve,15));
            K::storeu(Zc+x,vz);
            V pk=K::or_(K::slli(vz,4),stream);
            int n=W-x<32?W-x:32; __mmask32 m=(n==32)?(__mmask32)0xFFFFFFFFu:(__mmask32)((1u<<n)-1);
            _mm512_mask_storeu_epi16(orow+x,m,pk);
        }
        std::swap(Pu,Pc);std::swap(Zu,Zc);
    }
}

// ---------------- symbol layouts ----------------
struct LayoutC { std::vector<uint16_t> z; int steps_max=0, nl=0, bands=0; };
struct LayoutA { std::vector<uint16_t> pool; std::vector<int32_t> base; int nl=0, bands=0; };
struct LayoutB { std::vector<uint16_t> pool; int32_t start[2][16]; int nl=0; };

static LayoutC make_C(const uint16_t*pk,int W,int H,int nl){
    LayoutC L; L.nl=nl; L.steps_max=W+2*(nl-1); L.bands=(H+nl-1)/nl;
    L.z.assign((size_t)L.bands*L.steps_max*nl+64,0);
    for(int y=0;y<H;y++){int b=y/nl,i=y%nl;
        for(int x=0;x<W;x++) L.z[((size_t)b*L.steps_max+(x+2*i))*nl+i]=pk[(size_t)y*W+x]>>4;
    }
    return L;
}
static LayoutA make_A(const uint16_t*pk,int W,int H,int nl){
    LayoutA L; L.nl=nl; L.bands=(H+nl-1)/nl;
    L.base.assign((size_t)L.bands*nl*16,0);
    std::vector<uint16_t> q; q.reserve((size_t)W*H+4096);
    std::vector<uint16_t> row[16];
    for(int b=0;b<L.bands;b++){
        int rows=std::min(nl,H-b*nl);
        for(int i=0;i<nl;i++){
            for(int s=0;s<16;s++) row[s].clear();
            if(i<rows){ int y=b*nl+i;
                for(int x=0;x<W;x++){ uint16_t p=pk[(size_t)y*W+x]; row[p&15].push_back(p>>4); } }
            for(int s=0;s<16;s++){
                L.base[(size_t)b*nl*16+i*16+s]=(int32_t)q.size();
                q.insert(q.end(),row[s].begin(),row[s].end());
                q.push_back(0); q.push_back(0);
            }
        }
    }
    q.resize(q.size()+64,0);
    L.pool=std::move(q);
    return L;
}
// B: shared queues in wave order, one set of 16 queues per half-wave (lanes 0..N/2-1 and N/2..N-1).
// Splitting by half keeps vpconflictd inside one dword vector: no cross-half rank fix-up.
static LayoutB make_B(const uint16_t*pk,int W,int H,int nl){
    LayoutB L; L.nl=nl;
    int half=nl/2;
    std::vector<uint16_t> q[2][16];
    int bands=(H+nl-1)/nl;
    for(int b=0;b<bands;b++){
        int rows=std::min(nl,H-b*nl), steps=W+2*(rows-1);
        for(int T=0;T<steps;T++)for(int i=0;i<rows;i++){
            int x=T-2*i; if(x<0||x>=W)continue;
            uint16_t p=pk[(size_t)(b*nl+i)*W+x];
            q[i<half?0:1][p&15].push_back(p>>4);
        }
    }
    size_t tot=0; for(int h=0;h<2;h++)for(int s=0;s<16;s++) tot+=q[h][s].size()+2;
    L.pool.assign(tot+64,0);
    size_t off=0;
    for(int h=0;h<2;h++)for(int s=0;s<16;s++){
        L.start[h][s]=(int32_t)off;
        std::memcpy(L.pool.data()+off,q[h][s].data(),q[h][s].size()*2);
        off+=q[h][s].size()+2;
    }
    return L;
}

#include "transpose.inc"

// D2r model: permutation inside blocks of 32 symbols, 8 groups -> 256 words = 8 zmm,
// so the lookup is 4 vpermi2w + 3 blends instead of 2 gathers. High bits of raw pass through.
alignas(64) static uint16_t W_TABR[8*32];
static uint16_t W_ITABR[8*32];
static void wave_init_tabr(){
    uint32_t st=0x9E3779B9u;
    auto rnd=[&](){ st^=st<<13; st^=st>>17; st^=st<<5; return st; };
    for(int g=0;g<8;g++){
        for(int i=0;i<32;i++) W_TABR[g*32+i]=(uint16_t)i;
        for(int i=31;i>0;i--){ int j=(int)(rnd()%(uint32_t)(i+1)); uint16_t t=W_TABR[g*32+i]; W_TABR[g*32+i]=W_TABR[g*32+j]; W_TABR[g*32+j]=t; }
        for(int i=0;i<32;i++) W_ITABR[g*32+W_TABR[g*32+i]]=(uint16_t)i;
    }
}
static LayoutC make_D2R(const uint16_t*pk,int W,int H,int nl){
    LayoutC L; L.nl=nl; L.steps_max=W+2*(nl-1); L.bands=(H+nl-1)/nl;
    L.z.assign((size_t)L.bands*L.steps_max*nl+64,0);
    for(int y=0;y<H;y++){int b=y/nl,i=y%nl;
        for(int x=0;x<W;x++){ uint16_t p=pk[(size_t)y*W+x];
            L.z[((size_t)b*L.steps_max+(x+2*i))*nl+i]=(uint16_t)((p>>4)&0xFE0) | W_ITABR[(p&7)*32+((p>>4)&31)]; }
    }
    return L;
}

// D2 model tables: 8 fixed permutations of 0..511 (stand-in for a per-group entropy model).
alignas(64) static uint16_t W_TAB[8*512+2];   // flat, stride exactly 512; 2 words of gather overread padding at the end
static uint16_t W_ITAB[8][512];
static void wave_init_tab(){
    W_TAB[8*512]=0; W_TAB[8*512+1]=0;
    uint32_t st=0x1234567u;
    auto rnd=[&](){ st^=st<<13; st^=st>>17; st^=st<<5; return st; };
    for(int g=0;g<8;g++){
        for(int i=0;i<512;i++) W_TAB[g*512+i]=(uint16_t)i;
        for(int i=511;i>0;i--){ int j=(int)(rnd()%(uint32_t)(i+1)); uint16_t t=W_TAB[g*512+i]; W_TAB[g*512+i]=W_TAB[g*512+j]; W_TAB[g*512+j]=t; }
        for(int i=0;i<512;i++) W_ITAB[g][W_TAB[g*512+i]]=(uint16_t)i;
    }
}
// D2 layout: wave order (like C) but the encoder applies the INVERSE permutation of the group.
static LayoutC make_D2(const uint16_t*pk,int W,int H,int nl){
    LayoutC L; L.nl=nl; L.steps_max=W+2*(nl-1); L.bands=(H+nl-1)/nl;
    L.z.assign((size_t)L.bands*L.steps_max*nl+64,0);
    for(int y=0;y<H;y++){int b=y/nl,i=y%nl;
        for(int x=0;x<W;x++){ uint16_t p=pk[(size_t)y*W+x];
            L.z[((size_t)b*L.steps_max+(x+2*i))*nl+i]=W_ITAB[p&7][p>>4]; }
    }
    return L;
}

// ---------------- decoder state ----------------
template<class K>
struct WState {
    using V=typename K::V;
    V x1,x2,x3,z1,z2,z3;
    const int16_t* prevP; const uint16_t* prevZ;
    int16_t* out; int W,H,y0,nl;
    const uint16_t* zC=nullptr;      // C: band base
    const uint16_t* pool=nullptr;    // A/B
    const int32_t* baseA=nullptr;    // A: per-band cursors
    int32_t cur[K::N*16];            // A
    typename K::H Cg[8][2];          // D1: absolute cursors, group g, half h
    const uint16_t* tab=nullptr;     // D2: 8 permutations of 0..511
    int32_t ptr[2][16];              // B
    V laneoff_lo,laneoff_hi;         // A: lane*16 as dword offsets
    V rowoff_lo,rowoff_hi;           // (y0+i)*W as dword offsets
    // rANS (STREAM=6): 32 states = 32 lanes, persistent across bands
    __m512i rx0{},rx1{}; const uint16_t* wp=nullptr;
    const wrans::Model* rm=nullptr;
    uint16_t* zscr=nullptr;          // per-step z, for the next band's lane 0
    int16_t* xscr=nullptr;           // STORE=2: skewed pixel block, unskewed by the driver
    V Wv,Wm1,lane2,zero,one,three,e0,e1,e2,vt0,vt1,base,dummy;
    typename K::M lanevalid;
    int t,sw;
    alignas(64) int16_t lastbuf[K::N];
};

template<class K>
static void wstate_init(WState<K>& S,int16_t* out,int W,int H,int k,int nl){
    S.out=out; S.W=W; S.H=H; S.nl=nl; S.t=k?1:0; S.sw=k?7:8;
    S.zero=K::zero(); S.one=K::set1(1); S.three=K::set1(3);
    S.Wv=K::set1(W); S.Wm1=K::set1(W-1); S.lane2=K::lanes2();
    S.e0=K::set1(W_EDGE[S.t][0]-1); S.e1=K::set1(W_EDGE[S.t][1]-1); S.e2=K::set1(W_EDGE[S.t][2]-1);
    S.vt0=K::set1(W_VT[S.t][0]-1); S.vt1=K::set1(W_VT[S.t][1]-1);
    S.base=K::set1(S.t*8); S.dummy=K::set1(S.t?0:8);
    S.x1=S.x2=S.x3=S.z1=S.z2=S.z3=S.zero;
    int32_t lo[K::N/2],hi[K::N/2];
    for(int i=0;i<K::N/2;i++){lo[i]=i*16; hi[i]=(i+K::N/2)*16;}
    S.laneoff_lo=K::loadu(lo); S.laneoff_hi=K::loadu(hi);
    for(int h=0;h<2;h++)for(int s=0;s<16;s++) S.ptr[h][s]=0;
}

// one wavefront step; returns nothing, updates registers and writes pixels
template<class K,int MAP,int STREAM,int STORE=0,int ABL=0,int OPT=0>
static inline void wave_step(WState<K>& S,int T){
    using V=typename K::V; using M=typename K::M; using H=typename K::H; using MH=typename K::MH;
    const V zero=S.zero,one=S.one,three=S.three;
    V x=K::sub(K::set1(T),S.lane2);
    M act=(~K::lt(x,zero)) & K::lt(x,S.Wv) & S.lanevalid;
    M notlast=~K::eq(x,S.Wm1);
    V a=S.x1;
    V d=K::shiftmem(S.x1,S.prevP+T+1);
    V b=K::shiftmem(S.x2,S.prevP+T);
    V c=K::shiftmem(S.x3,S.prevP+T-1);
    V zr=K::shiftmem(S.z1,S.prevZ+T+1);
    V zc=K::shiftmem(S.z2,S.prevZ+T);
    V zl=K::shiftmem(S.z3,S.prevZ+T-1);
    M x0=K::eq(x,zero);
    a=K::mblend(x0,a,b); c=K::mblend(x0,c,b);  // x=0: a=c=b (c is used by the reconstruction!)
    V ga=K::sub(c,a), gb=K::sub(c,b);
    V gd=K::mblend(~notlast,K::sub(d,b),zero); // x=W-1: d=b
    V aa=K::abs16(ga),ab=K::abs16(gb),ad=K::abs16(gd);
    V qa=zero,qb=zero,qd=zero;
    qa=K::madd(qa,K::gt(aa,S.e0),qa,one); qa=K::madd(qa,K::gt(aa,S.e1),qa,one); qa=K::madd(qa,K::gt(aa,S.e2),qa,one);
    qb=K::madd(qb,K::gt(ab,S.e0),qb,one); qb=K::madd(qb,K::gt(ab,S.e1),qb,one); qb=K::madd(qb,K::gt(ab,S.e2),qb,one);
    qd=K::madd(qd,K::gt(ad,S.e0),qd,one); qd=K::madd(qd,K::gt(ad,S.e1),qd,one); qd=K::madd(qd,K::gt(ad,S.e2),qd,one);
    qa=K::msub(qa,K::lt(ga,zero),zero,qa); qb=K::msub(qb,K::lt(gb,zero),zero,qb); qd=K::msub(qd,K::lt(gd,zero),zero,qd);
    V t3=K::sub(three,qa);
    V sec=K::add(K::sub(K::slli(t3,3),t3),K::add(qb,three));
    V vv=K::vmax(K::vmax(zl,zc),zr);
    V lv=zero;
    lv=K::madd(lv,K::gt(vv,S.vt0),lv,one); lv=K::madd(lv,K::gt(vv,S.vt1),lv,one);
    V grp;
    if(ABL==1) grp=zero;                       // ablation: context map switched off
    else if(MAP==0) grp=K::group(sec,qd,lv,S.t);
    else{
        V key=K::add(K::mullo(K::add(K::mullo(sec,K::set1(7)),K::add(qd,three)),three),lv);
        grp=K::gather_group(key,S.t);
    }
    V stream=K::add(S.base,grp);
    // MED offset f and sign s
    V lo=K::vmin(ga,gb),hi=K::vmax(ga,gb);
    V f=K::vmin(K::vmax(K::add(ga,gb),lo),hi);
    V sa=zero; sa=K::madd(sa,K::gt(ga,zero),sa,one); sa=K::msub(sa,K::lt(ga,zero),sa,one);
    V sb=zero; sb=K::madd(sb,K::gt(gb,zero),sb,one); sb=K::msub(sb,K::lt(gb,zero),sb,one);
    V comb=K::add(K::add(K::slli(sa,2),K::slli(sb,1)),one);
    M sneg=K::lt(comb,zero);
    // ---- symbol read ----
    V z;
    if(ABL==2){                                // ablation: stream machinery switched off
        z=K::loadu(S.zscr+(size_t)T*K::N);
        asm volatile("" :: "v"(stream));
    } else if(STREAM==0){
        // C: symbols are preordered, but the context/group is still computed every step.
        // Without this barrier the compiler deletes q7 + the whole context map (v1 bug).
        asm volatile("" :: "v"(stream));
        z=K::loadu(S.zC+(size_t)T*K::N);
    } else if(STREAM==1){
        H ilo=K::hadd(K::wlo(stream),S.laneoff_lo), ihi=K::hadd(K::whi(stream),S.laneoff_hi);
        H clo=K::gatherH(K::mlo(act),ilo,S.cur,4), chi=K::gatherH(K::mhi(act),ihi,S.cur,4);
        H zlo=K::gatherH(K::mlo(act),clo,S.pool,2), zhi=K::gatherH(K::mhi(act),chi,S.pool,2);
        K::scatterH(S.cur,K::mlo(act),ilo,K::hadd(clo,K::hset1(1)),4);
        K::scatterH(S.cur,K::mhi(act),ihi,K::hadd(chi,K::hset1(1)),4);
        z=K::pack(zlo,zhi);
    } else if(STREAM==3){
        // D1: cursors live in registers (8 groups x 2 halves), no cursor gather, no scatter.
        typename K::H glo=K::wlo(grp), ghi=K::whi(grp);
        typename K::H clo=K::hzero(), chi=K::hzero();
        for(int g=0;g<8;g++){
            typename K::MH mlo=K::heq(glo,K::hset1(g)), mhi=K::heq(ghi,K::hset1(g));
            clo=K::hsel(clo,mlo,S.Cg[g][0]); chi=K::hsel(chi,mhi,S.Cg[g][1]);
            S.Cg[g][0]=K::haddm(S.Cg[g][0],mlo&K::mlo(act),K::hset1(1));
            S.Cg[g][1]=K::haddm(S.Cg[g][1],mhi&K::mhi(act),K::hset1(1));
        }
        typename K::H zlo=K::gatherH(K::mlo(act),clo,S.pool,2), zhi=K::gatherH(K::mhi(act),chi,S.pool,2);
        z=K::pack(zlo,zhi);
    } else if(STREAM==6){
        // ---- D3: real word-rANS, 32 states = 32 lanes, one shared word stream ----
        using Kk=K512;
        const wrans::Model& R=*S.rm;
        H glo=K::wlo(grp), ghi=K::whi(grp);
        MH mlo=K::mlo(act), mhi=K::mhi(act);
        H x0=S.rx0, x1=S.rx1;
        H slot0=K::hand(x0,K::hset1((int)wrans::M-1)), slot1=K::hand(x1,K::hset1((int)wrans::M-1));
        H li0=K::hadd(K::hmullo(glo,K::hset1((int)wrans::M)),slot0);
        H li1=K::hadd(K::hmullo(ghi,K::hset1((int)wrans::M)),slot1);
        H sy0,sy1;
        if(ABL==4){   // ablation: symbol gather replaced by a plain load
            sy0=K::hand(Kk::loadu(R.lut),K::hset1(255)); sy1=K::hand(Kk::loadu(R.lut+32),K::hset1(255));
            asm volatile("" :: "v"(li0),"v"(li1));
        } else {
            sy0=K::hand(K::gatherH(mlo,li0,R.lut,1),K::hset1(255));
            sy1=K::hand(K::gatherH(mhi,li1,R.lut,1),K::hset1(255));
        }
        H fi0=K::hadd(K::hmullo(glo,K::hset1(256)),sy0), fi1=K::hadd(K::hmullo(ghi,K::hset1(256)),sy1);
        H e0=K::gatherH(mlo,fi0,R.fs[0],4), e1=K::gatherH(mhi,fi1,R.fs[0],4);
        H f0=K::hsrli(e0,16), f1=K::hsrli(e1,16);
        H st0=K::hand(e0,K::hset1(0xFFFF)), st1=K::hand(e1,K::hset1(0xFFFF));
        H v0=K::hsub(K::hadd(K::hmullo(f0,K::hsrli(x0,wrans::SCALE)),slot0),st0);
        H v1=K::hsub(K::hadd(K::hmullo(f1,K::hsrli(x1,wrans::SCALE)),slot1),st1);
        MH n0=K::hltu(v0,K::hset1((int)wrans::L))&mlo, n1=K::hltu(v1,K::hset1((int)wrans::L))&mhi;
        H w0=K::expandw(S.wp,n0); S.wp+=__builtin_popcount((unsigned)n0);
        H w1=K::expandw(S.wp,n1); S.wp+=__builtin_popcount((unsigned)n1);
        x0=K::hselv(v0,n0,K::hor(K::hslli(v0,16),w0));
        x1=K::hselv(v1,n1,K::hor(K::hslli(v1,16),w1));
        // escape: second rANS step (raw n bits) on the escaped lanes only
        H z0=sy0,z1=sy1;
        if(ABL!=3){
            MH c0=K::heq(sy0,K::hset1(R.E))&mlo, c1=K::heq(sy1,K::hset1(R.E))&mhi;
            // OPT=1: the whole second rANS step is skipped when no lane escaped. With 0.15-3%
            // escapes most steps have none, so the branch is well predicted (measured below).
            if(OPT!=1 || (c0|c1)){
            H nm=K::hset1((1<<R.n)-1);
            H b0=K::hand(x0,nm), b1=K::hand(x1,nm);
            H u0=K::hsrlv(x0,K::hset1(R.n)), u1=K::hsrlv(x1,K::hset1(R.n));
            MH d0=K::hltu(u0,K::hset1((int)wrans::L))&c0, d1=K::hltu(u1,K::hset1((int)wrans::L))&c1;
            H q0=K::expandw(S.wp,d0); S.wp+=__builtin_popcount((unsigned)d0);
            H q1=K::expandw(S.wp,d1); S.wp+=__builtin_popcount((unsigned)d1);
            u0=K::hselv(u0,d0,K::hor(K::hslli(u0,16),q0));
            u1=K::hselv(u1,d1,K::hor(K::hslli(u1,16),q1));
            x0=K::hselv(x0,c0,u0); x1=K::hselv(x1,c1,u1);
            z0=K::hselv(z0,c0,K::hadd(K::hset1(R.E),b0));
            z1=K::hselv(z1,c1,K::hadd(K::hset1(R.E),b1));
            }
        }
        // inactive lanes keep their state and produce z=0
        S.rx0=K::hselv(S.rx0,mlo,x0); S.rx1=K::hselv(S.rx1,mhi,x1);
        z=K::pack(K::hselv(K::hzero(),mlo,z0),K::hselv(K::hzero(),mhi,z1));
    } else if(STREAM==5){
        // D2r: same single wave-order stream, but the model table lives in 8 zmm registers.
        V raw=K::loadu(S.zC+(size_t)T*K::N);
        V idx=K::add(K::mullo(grp,K::set1(32)),K::and_(raw,K::set1(31)));
        V t0=K::loadu(W_TABR),t1=K::loadu(W_TABR+32),t2=K::loadu(W_TABR+64),t3=K::loadu(W_TABR+96);
        V t4=K::loadu(W_TABR+128),t5=K::loadu(W_TABR+160),t6=K::loadu(W_TABR+192),t7=K::loadu(W_TABR+224);
        V p0=K::perm2w(t0,idx,t1),p1=K::perm2w(t2,idx,t3),p2=K::perm2w(t4,idx,t5),p3=K::perm2w(t6,idx,t7);
        typename K::M m6=K::test(idx,K::set1(64)),m7=K::test(idx,K::set1(128));
        V v=K::mblend(m7,K::mblend(m6,p0,p1),K::mblend(m6,p2,p3));
        z=K::mblend(~act,K::add(K::and_(raw,K::set1((int)0xFE0)),v),zero);  // inactive lanes must feed z=0
    } else if(STREAM==4){
        // D2: one stream in wave order; the group selects the entropy model (TAB permutation).
        V raw=K::loadu(S.zC+(size_t)T*K::N);
        V idx=K::add(K::mullo(grp,K::set1(512)),raw);
        typename K::H zlo=K::gatherH(K::mlo(act),K::wlo(idx),S.tab,2), zhi=K::gatherH(K::mhi(act),K::whi(idx),S.tab,2);
        z=K::pack(zlo,zhi);
    } else {
        V st=K::mblend(~act,stream,S.dummy);   // inactive lanes -> unused stream id
        H slo=K::wlo(st), shi=K::whi(st);
        H rlo=K::hpopcnt(K::hconflict(slo)), rhi=K::hpopcnt(K::hconflict(shi));
        // last lane of each stream inside this half: no later equal lane
        MH llo=K::heq0(K::hrev(K::hconflict(K::hrev(slo)))), lhi=K::heq0(K::hrev(K::hconflict(K::hrev(shi))));
        H blo=K::gatherH(K::mlo(act),slo,S.ptr[0],4), bhi=K::gatherH(K::mhi(act),shi,S.ptr[1],4);
        H plo=K::hadd(blo,rlo), phi=K::hadd(bhi,rhi);
        H zlo=K::gatherH(K::mlo(act),plo,S.pool,2), zhi=K::gatherH(K::mhi(act),phi,S.pool,2);
        K::scatterH(S.ptr[0],K::mlo(act)&llo,slo,K::hadd(plo,K::hset1(1)),4);
        K::scatterH(S.ptr[1],K::mhi(act)&lhi,shi,K::hadd(phi,K::hset1(1)),4);
        z=K::pack(zlo,zhi);
    }
    z=K::and_(z,K::set1(0xFFFF));
    // e = s * unzigzag(z);  unzz: h=z>>1, odd=z&1 -> (h+odd) negated when odd
    V h=K::srli(z,1), odd=K::and_(z,one);
    V uz=K::add(h,odd);
    uz=K::msub(uz,K::test(odd,one),zero,uz);
    V e=K::msub(uz,sneg,zero,uz);
    V val=K::add(K::sub(c,f),e);
    val=K::and_(val,K::set1(S.t?0x1FF:0xFF));
    if(S.t) val=K::srai(K::slli(val,7),7);
    // pipeline
    S.x3=S.x2; S.x2=S.x1; S.x1=val;
    S.z3=S.z2; S.z2=S.z1; S.z1=z;
    // ---- store: dword scatter into the lane's own row (x and x+1), last column scalar ----
    H plo=K::hadd(K::wlo(x),S.rowoff_lo), phi=K::hadd(K::whi(x),S.rowoff_hi);
    if(STORE==0) K::store_px(S.out,act,notlast,plo,phi,val,K::wlo(val),K::whi(val));
    K::storeu(S.lastbuf,val);
    K::storeu(S.zscr+(size_t)T*K::N,z);
    if(STORE>=2) K::storeu(S.xscr+(size_t)T*K::N,val);
#ifdef WAVE_DEBUG
    { alignas(64) int16_t bx[K::N],bv[K::N],bz[K::N],bs[K::N];
      K::storeu(bx,x);K::storeu(bv,val);K::storeu(bz,z);K::storeu(bs,stream);
      if(T<10){printf("T=%d act=%08x nl=%d | ",T,(unsigned)act,S.nl);
        for(int i=0;i<4;i++)printf("L%d x=%d val=%d z=%d s=%d ; ",i,bx[i],bv[i],bz[i],bs[i]);printf("\n");}
    }
#endif
    if(STORE==0){ int il=(T-(S.W-1));
      if(il>=0 && !(il&1)){ il>>=1; if(il<S.nl) S.out[(size_t)(S.y0+il)*S.W+S.W-1]=S.lastbuf[il]; } }
}

// ---------------- band driver ----------------
struct RansSrc { const wrans::Model* m; const uint16_t* words; };   // words = block start (states first)

template<class K,int MAP,int STREAM,int WAVES,int STORE=0,int ABL=0,int OPT=0>
static void wave_decode(int16_t* out[WAVES],int W,int H,int k[WAVES],
                        const LayoutC* LC[WAVES],const LayoutA* LA[WAVES],const LayoutB* LB[WAVES],
                        const RansSrc* RS[WAVES]=nullptr){
    const int nl=K::N;
    const int pad=W+2*nl+128;
    std::vector<int16_t> bp[WAVES]; std::vector<uint16_t> bz[WAVES],zl[WAVES],zs[WAVES]; std::vector<int16_t> xs[WAVES];
    WState<K> S[WAVES];
    for(int w=0;w<WAVES;w++){
        bp[w].assign(pad,0); bz[w].assign(pad,0); zl[w].assign(pad,0);
        zs[w].assign((size_t)(W+4*nl)*nl+256,0); xs[w].assign((size_t)(W+4*nl)*nl+256,0);
        wstate_init<K>(S[w],out[w],W,H,k[w],nl);
        S[w].prevP=bp[w].data()+64; S[w].prevZ=bz[w].data()+64; S[w].zscr=zs[w].data()+64; S[w].xscr=xs[w].data()+64;
        if(STREAM==1||STREAM==3) S[w].pool=LA[w]->pool.data();
        if(STREAM==4) S[w].tab=W_TAB;
        if(STREAM==6){
            S[w].rm=RS[w]->m;
            const uint16_t* h=RS[w]->words;
            int32_t st[K::N];
            for(int i=0;i<K::N;i++) st[i]=(int32_t)((uint32_t)h[2*i]|((uint32_t)h[2*i+1]<<16));
            S[w].rx0=K::loadu(st); S[w].rx1=K::loadu(st+K::N/2);
            S[w].wp=h+2*K::N;
        }
        if(STREAM==2){ S[w].pool=LB[w]->pool.data();
            for(int h=0;h<2;h++)for(int s=0;s<16;s++) S[w].ptr[h][s]=LB[w]->start[h][s]; }
    }
    int bands=(H+nl-1)/nl;
    for(int b=0;b<bands;b++){
        int y0=b*nl, rows=std::min(nl,H-y0), steps=W+2*(rows-1);
        for(int w=0;w<WAVES;w++){
            S[w].y0=y0; S[w].nl=rows;
            S[w].lanevalid=(typename K::M)(rows>=nl?(~(typename K::M)0):((((uint64_t)1)<<rows)-1));
            S[w].x1=S[w].x2=S[w].x3=S[w].z1=S[w].z2=S[w].z3=S[w].zero;
            int32_t rl[K::N/2],rh[K::N/2];
            for(int i=0;i<K::N/2;i++){rl[i]=(y0+i)*W; rh[i]=(y0+i+K::N/2)*W;}
            S[w].rowoff_lo=K::loadu(rl); S[w].rowoff_hi=K::loadu(rh);
            int16_t* pp=bp[w].data()+64; uint16_t* pz=bz[w].data()+64;
            if(b==0){ std::memset(pp-1,0,(W+2)*sizeof(int16_t)); std::memset(pz-1,0,(W+2)*sizeof(uint16_t)); }
            else{
                std::memcpy(pp,out[w]+(size_t)(y0-1)*W,W*sizeof(int16_t));
                std::memcpy(pz,zl[w].data()+64,W*sizeof(uint16_t));
                pp[-1]=0; pp[W]=0; pz[-1]=0; pz[W]=0;
            }
            if(STREAM==0||STREAM==4||STREAM==5) S[w].zC=LC[w]->z.data()+(size_t)b*LC[w]->steps_max*nl;
            if(STREAM==1) std::memcpy(S[w].cur,LA[w]->base.data()+(size_t)b*nl*16,sizeof(S[w].cur));
            if(STREAM==3){
                const int32_t* bs=LA[w]->base.data()+(size_t)b*nl*16;
                int32_t tmp[K::N];
                for(int g=0;g<8;g++){
                    for(int i=0;i<K::N;i++) tmp[i]=bs[i*16+S[w].t*8+g];
                    S[w].Cg[g][0]=K::loadu(tmp); S[w].Cg[g][1]=K::loadu(tmp+K::N/2);
                }
            }
        }
        if(STORE>=2){
            for(int T0=0;T0<steps;T0+=nl){
                int Tend=std::min(T0+nl,steps);
                for(int T=T0;T<Tend;T++)
                    for(int w=0;w<WAVES;w++) wave_step<K,MAP,STREAM,STORE,ABL,OPT>(S[w],T);
                for(int w=0;w<WAVES;w++){
                    int16_t* sc=S[w].xscr+(size_t)T0*nl; int16_t* o=S[w].out;
                    if(STORE==2){
                        for(int i=0;i<rows;i++){
                            int xa=T0-2*i;
                            int ja=std::max(0,-xa), jb=std::min(Tend-T0,W-xa);
                            int16_t* dst=o+(size_t)(y0+i)*W+xa;
                            const int16_t* src=sc+i;
                            for(int j=ja;j<jb;j++) dst[j]=src[(size_t)j*nl];
                        }
                    } else {
                        if(Tend-T0<nl) std::memset(sc+(size_t)(Tend-T0)*nl,0,(size_t)(nl-(Tend-T0))*nl*sizeof(int16_t));
                        if(nl==32){ __m512i v[32]; transpose32(sc,v);
                            for(int i=0;i<rows;i++){
                                int xa=T0-2*i, ja=std::max(0,-xa), jb=std::min(nl,W-xa);
                                if(ja>=jb) continue;
                                uint64_t m=((1ull<<jb)-1) & ~((1ull<<ja)-1);
                                _mm512_mask_storeu_epi16(o+(size_t)(y0+i)*W+xa,(__mmask32)m,v[i]);
                            }
                        } else { __m256i v[16]; transpose16(sc,v);
                            for(int i=0;i<rows;i++){
                                int xa=T0-2*i, ja=std::max(0,-xa), jb=std::min(nl,W-xa);
                                if(ja>=jb) continue;
                                uint64_t m=((1ull<<jb)-1) & ~((1ull<<ja)-1);
                                _mm256_mask_storeu_epi16(o+(size_t)(y0+i)*W+xa,(__mmask16)m,v[i]);
                            }
                        }
                    }
                }
            }
        } else {
            for(int T=0;T<steps;T++)
                for(int w=0;w<WAVES;w++) wave_step<K,MAP,STREAM,STORE,ABL,OPT>(S[w],T);
        }
        for(int w=0;w<WAVES;w++){
            uint16_t* zd=zl[w].data()+64;
            const uint16_t* sc=S[w].zscr;
            for(int x=0;x<W;x++) zd[x]=sc[(size_t)(x+2*(rows-1))*nl+(rows-1)];
        }
    }
}

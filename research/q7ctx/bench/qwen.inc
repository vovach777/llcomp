// ctx4d_q7ctx_avx512.cpp - HLC5 4-D encoder on the two-stage q7ctx map (AVX-512 VBMI, 32 lanes)
// build: g++ -O3 -std=c++17 -mavx512f -mavx512bw -mavx512vbmi ctx4d_q7ctx_avx512.cpp -o ctx4d_q7ctx
// usage: ctx4d_q7ctx image.ppm q7d_max3_groups.csv   (CSV only for the OLD-map bpp baseline)
#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include "../q7ctx_avx512.h"   // pulls q7lut_lut.h: LUT1, LUT2_G8, GOLDEN_G8, Q7CTX_*

static const int EDGE[2][3]={{1,3,10},{1,3,7}};
static const int VT[2][2]={{8,32},{3,8}};
static uint8_t G_old[2][1029];

static int q7r(int x,int t){int a=abs(x),q=(a>=EDGE[t][0])+(a>=EDGE[t][1])+(a>=EDGE[t][2]);return x<0?-q:q;}
static int sgn(int x){return (x>0)-(x<0);}
static int wrapv(int e,int nb){int m=1<<nb;e&=m-1;return e>=m/2?e-m:e;}
static int zz(int e){return e>=0?2*e:-2*e-1;}
static int unzz(int z){return (z&1)?-((z+1)>>1):(z>>1);}

// scalar two-stage group, identical to the SIMD kernel (for the scalar decoder)
static int ctx_group(int t,int qa,int qb,int qd,int level){
    int sec=(3-qa)*7+(qb+3), v=LUT1[t][sec], cls=v>>1, flip=v&1;
    if(sec==Q7CTX_FLAT_SECTOR && qd<0) flip=1;
    int qdp=flip?-qd:qd;
    return LUT2_G8[t][(cls*7+qdp+3)*3+level];
}
struct Ctx{int stream,s,c,f;};
template<class GF>
static Ctx context(const std::vector<int>&P,const std::vector<int>&Zup,int W,int x,int y,int t,GF grp){
    auto at=[&](int xx,int yy){return P[(size_t)yy*W+xx];};
    int b=y?at(x,y-1):0, a=x?at(x-1,y):b, c=(x&&y)?at(x-1,y-1):b;
    int d=y?(x+1<W?at(x+1,y-1):b):0;
    int ga=c-a,gb=c-b,gd=d-b, v=0;
    if(y){int zl=x?Zup[x-1]:0,zc=Zup[x],zr=x+1<W?Zup[x+1]:0;v=std::max({zl,zc,zr});}
    int level=(v>=VT[t][0])+(v>=VT[t][1]);
    int s=ga?sgn(ga):(gb?sgn(gb):1);
    int lo=std::min(ga,gb),hi=std::max(ga,gb),f=std::min(std::max(ga+gb,lo),hi);
    return {t*8+grp(t,q7r(ga,t),q7r(gb,t),q7r(gd,t),level),s,c,f};
}
static bool load_old(const char*path){
    FILE*fp=fopen(path,"r");if(!fp)return false;char line[512];int n[2]={0,0};
    if(!fgets(line,sizeof line,fp)){fclose(fp);return false;}
    while(fgets(line,sizeof line,fp)){
        char pl[8];int t1,t2,g,sec,dc,lv,gr;long sm;
        if(sscanf(line,"%7[^,],%d,%d,%d,%d,%d,%d,%d,%ld",pl,&t1,&t2,&g,&sec,&dc,&lv,&gr,&sm)!=9)continue;
        if(g!=8)continue;
        int t=pl[0]=='Y'?0:1;G_old[t][((sec-1)*7+dc)*3+lv]=(uint8_t)gr;n[t]++;
    }
    fclose(fp);return n[0]==1029&&n[1]==1029;
}

// ---- AVX-512 helpers ----
static inline __m512i q7s(__m512i g,__m512i e0,__m512i e1,__m512i e2){
    const __m512i zero=_mm512_setzero_si512(),one=_mm512_set1_epi16(1);
    __m512i a=_mm512_abs_epi16(g);
    __m512i q=zero;
    q=_mm512_mask_add_epi16(q,_mm512_cmpgt_epi16_mask(a,e0),q,one);
    q=_mm512_mask_add_epi16(q,_mm512_cmpgt_epi16_mask(a,e1),q,one);
    q=_mm512_mask_add_epi16(q,_mm512_cmpgt_epi16_mask(a,e2),q,one);   // |q| 0..3
    return _mm512_mask_sub_epi16(q,_mm512_cmplt_epi16_mask(g,zero),zero,q); // signed
}
static inline __m512i sgnv(__m512i g){
    const __m512i zero=_mm512_setzero_si512(),one=_mm512_set1_epi16(1);
    __m512i s=zero;
    s=_mm512_mask_add_epi16(s,_mm512_cmpgt_epi16_mask(g,zero),s,one);
    s=_mm512_mask_sub_epi16(s,_mm512_cmplt_epi16_mask(g,zero),s,one);
    return s;
}

static void encode_plane_avx512(const int16_t*__restrict P,uint16_t*__restrict out,int W,int H,int k){
    const int t=k?1:0, nb=k?9:8, sw=16-nb;
    const __m512i e0=_mm512_set1_epi16(EDGE[t][0]-1),e1=_mm512_set1_epi16(EDGE[t][1]-1),e2=_mm512_set1_epi16(EDGE[t][2]-1);
    const __m512i vt0=_mm512_set1_epi16(VT[t][0]-1),vt1=_mm512_set1_epi16(VT[t][1]-1);
    const __m512i three=_mm512_set1_epi16(3),one=_mm512_set1_epi16(1),zero=_mm512_setzero_si512();
    const __m512i base=_mm512_set1_epi16(t*8);
    const int stride=((W+96)+31)&~31;
    std::vector<int16_t> bPu(stride,0),bPc(stride,0),bZu(stride,0),bZc(stride,0);
    int16_t*Pu=bPu.data()+32,*Pc=bPc.data()+32,*Zu=bZu.data()+32,*Zc=bZc.data()+32;
    for(int y=0;y<H;y++){
        std::memcpy(Pc,P+(size_t)y*W,W*sizeof(int16_t));
        if(y==0){std::memset(Pu-1,0,(W+2)*sizeof(int16_t));Pc[-1]=0;std::memset(Zu-1,0,(W+2)*sizeof(int16_t));}
        else{Pc[-1]=Pu[0];Pu[-1]=Pu[0];Pu[W]=Pu[W-1];Zu[-1]=0;Zu[W]=0;}
        uint16_t*orow=out+(size_t)y*W;
        for(int x=0;x<W;x+=32){
            __m512i vx=_mm512_loadu_si512(Pc+x),va=_mm512_loadu_si512(Pc+x-1);
            __m512i vb=_mm512_loadu_si512(Pu+x),vc=_mm512_loadu_si512(Pu+x-1),vd=_mm512_loadu_si512(Pu+x+1);
            __m512i ga=_mm512_sub_epi16(vc,va),gb=_mm512_sub_epi16(vc,vb),gd=_mm512_sub_epi16(vd,vb);
            __m512i qa=q7s(ga,e0,e1,e2),qb=q7s(gb,e0,e1,e2),qd=q7s(gd,e0,e1,e2);
            __m512i t3=_mm512_sub_epi16(three,qa);
            __m512i sec=_mm512_add_epi16(_mm512_sub_epi16(_mm512_slli_epi16(t3,3),t3),_mm512_add_epi16(qb,three));
            __m512i zl=_mm512_loadu_si512(Zu+x-1),zc=_mm512_loadu_si512(Zu+x),zr=_mm512_loadu_si512(Zu+x+1);
            __m512i vv=_mm512_max_epi16(_mm512_max_epi16(zl,zc),zr);
            __m512i lv=zero;
            lv=_mm512_mask_add_epi16(lv,_mm512_cmpgt_epi16_mask(vv,vt0),lv,one);
            lv=_mm512_mask_add_epi16(lv,_mm512_cmpgt_epi16_mask(vv,vt1),lv,one);
            __m512i grp=q7ctx_group_avx512(sec,qd,lv,t);
            __m512i stream=_mm512_add_epi16(base,grp);
            __m512i lo=_mm512_min_epi16(ga,gb),hi=_mm512_max_epi16(ga,gb);
            __m512i f=_mm512_min_epi16(_mm512_max_epi16(_mm512_add_epi16(ga,gb),lo),hi);
            __m512i comb=_mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(sgnv(ga),2),_mm512_slli_epi16(sgnv(gb),1)),one);
            __m512i diff=_mm512_add_epi16(_mm512_sub_epi16(vx,vc),f);
            __m512i sd=_mm512_mask_sub_epi16(diff,_mm512_cmplt_epi16_mask(comb,zero),zero,diff);
            __m512i ve=_mm512_srai_epi16(_mm512_slli_epi16(sd,sw),sw);
            __m512i vz=_mm512_xor_si512(_mm512_slli_epi16(ve,1),_mm512_srai_epi16(ve,15));
            _mm512_storeu_si512(Zc+x,vz);
            __m512i pk=_mm512_or_si512(_mm512_slli_epi16(vz,4),stream);
            int n=W-x<32?W-x:32; __mmask32 m=(n==32)?(__mmask32)0xFFFFFFFFu:(__mmask32)((1u<<n)-1);
            _mm512_mask_storeu_epi16(orow+x,m,pk);
        }
        std::swap(Pu,Pc);std::swap(Zu,Zc);
    }
}

// scalar decoder on the NEW map: demux packed into 16 queues by the ENCODER's stream id,
// then decode reading from the RE-DERIVED stream. Catches both z-path and stream-id errors.
static bool decode_plane_new(const uint16_t*__restrict packed,const std::vector<int>&P,int W,int H,int k){
    int t=k?1:0,nb=k?9:8;
    std::vector<uint16_t>q[16];
    for(size_t i=0;i<(size_t)W*H;i++) q[packed[i]&15].push_back(packed[i]>>4);
    size_t rd[16]={0};
    std::vector<int>Q((size_t)W*H,0),Zu(W,0),Zc(W,0);
    auto grp=[](int t,int qa,int qb,int qd,int l){return ctx_group(t,qa,qb,qd,l);};
    for(int y=0;y<H;y++){for(int x=0;x<W;x++){
        Ctx C=context(Q,Zu,W,x,y,t,grp);
        if(rd[C.stream]>=q[C.stream].size()){printf("STREAM UNDERRUN k=%d %d,%d s=%d\n",k,x,y,C.stream);return false;}
        int z=q[C.stream][rd[C.stream]++];
        int e=C.s*unzz(z),val=C.c-C.f+e; val=k?wrapv(val,nb):(val&((1<<nb)-1));
        Q[(size_t)y*W+x]=val;Zc[x]=z;
        if(val!=P[(size_t)y*W+x]){printf("MISMATCH k=%d %d,%d\n",k,x,y);return false;}
    }std::swap(Zu,Zc);}
    return true;
}
static double bpp_packed(const uint16_t*pk,int W,int H){
    double bits=0;for(int s=0;s<16;s++){std::vector<size_t>h(512,0);size_t n=0;
        for(size_t i=0;i<(size_t)W*H;i++)if((pk[i]&15)==s){h[pk[i]>>4]++;n++;}
        for(auto c:h)if(c)bits-=c*std::log2((double)c/n);}
    return bits/((double)W*H);
}
static double bpp_old(const std::vector<int>&P,int W,int H,int k){
    int t=k?1:0,nb=k?9:8;std::vector<int>Zu(W,0),Zc(W,0);std::vector<uint16_t>st[16];
    auto grp=[](int t,int qa,int qb,int qd,int l){return (int)G_old[t][(((3-qa)*7+(qb+3))*7+(qd+3))*3+l];};
    for(int y=0;y<H;y++){for(int x=0;x<W;x++){
        Ctx C=context(P,Zu,W,x,y,t,grp);int e=wrapv(C.s*(P[(size_t)y*W+x]-C.c+C.f),nb),z=zz(e);
        Zc[x]=z;st[C.stream].push_back((uint16_t)z);}std::swap(Zu,Zc);}
    double bits=0;for(int s=0;s<16;s++){if(st[s].empty())continue;std::vector<size_t>h(512,0);
        for(auto z:st[s])h[z]++;
        size_t n=st[s].size();for(auto c:h)if(c)bits-=c*std::log2((double)c/n);}
    return bits/((double)W*H);
}
int qwen_main(int argc,char**argv){
    if(argc<3){fprintf(stderr,"usage: %s image.ppm groups.csv\n",argv[0]);return 1;}
    if(!load_old(argv[2])){fprintf(stderr,"bad groups CSV\n");return 1;}
    FILE*fp=fopen(argv[1],"rb");int W,H,mx;
    if(!fp||fscanf(fp,"P6 %d %d %d",&W,&H,&mx)!=3){fprintf(stderr,"need P6 PPM\n");return 1;}
    fgetc(fp);std::vector<uint8_t>rgb((size_t)W*H*3);
    if(fread(rgb.data(),1,rgb.size(),fp)!=rgb.size())return 1;
    fclose(fp);
    size_t N=(size_t)W*H;std::vector<int16_t>P16[3];std::vector<int>Pi[3];
    for(int k=0;k<3;k++){P16[k].resize(N+64,0);Pi[k].resize(N);}
    for(size_t i=0;i<N;i++){int R=rgb[3*i],Gc=rgb[3*i+1],B=rgb[3*i+2];
        int Y=(R+2*Gc+B)>>2,U=B-Gc,V=R-Gc;
        P16[0][i]=Y;P16[1][i]=U;P16[2][i]=V;Pi[0][i]=Y;Pi[1][i]=U;Pi[2][i]=V;}
    std::vector<uint16_t>pk((N+64)*3,0);bool ok=true;double bnew=0,bold=0;
    for(int k=0;k<3;k++){
        encode_plane_avx512(P16[k].data(),pk.data()+k*(N+32),W,H,k);
        ok&=decode_plane_new(pk.data()+k*(N+32),Pi[k],W,H,k);
        bnew+=bpp_packed(pk.data()+k*(N+32),W,H);
        bold+=bpp_old(Pi[k],W,H,k);
    }
    printf("roundtrip %s\n",ok?"OK":"FAILED");
    printf("bpp old1029 %.4f  new2stage %.4f  delta %+.4f (%+.3f%%)\n",bold,bnew,bnew-bold,100*(bnew-bold)/bold);
    return ok?0:2;
}

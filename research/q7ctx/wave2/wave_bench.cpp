// wave_bench.cpp - ns/px of the wavefront decoder variants vs the raster encoder.
// Plane-at-a-time to fit in 1 GB RAM. usage: wave_bench groups.csv reps image.ppm [...]
#include "wave_dec.h"
#include <chrono>
#include <string>

static std::vector<uint8_t> readppm(const char*p,int&W,int&H){
    FILE*f=fopen(p,"rb"); if(!f){fprintf(stderr,"no %s\n",p);exit(1);} int mx;
    if(fscanf(f,"P6 %d %d %d",&W,&H,&mx)!=3)exit(1); fgetc(f);
    std::vector<uint8_t> v((size_t)W*H*3);
    if(fread(v.data(),1,v.size(),f)!=v.size())exit(1); fclose(f); return v;
}
using clk=std::chrono::steady_clock;
static double secs(clk::time_point a,clk::time_point b){return std::chrono::duration<double>(b-a).count();}
static void mkplane(const std::vector<uint8_t>&rgb,int16_t*P,size_t N,int k){
    for(size_t j=0;j<N;j++){int r=rgb[3*j],g=rgb[3*j+1],b=rgb[3*j+2];
        P[j]= k==0?((r+2*g+b)>>2) : (k==1? b-g : r-g);}
}
struct Ctx3 { std::vector<int16_t> P[2],O[2]; std::vector<uint16_t> pk[2]; };

template<class K,int MAP,int STREAM,int STORE,int ABL=0>
static double run1(const std::vector<uint8_t>&rgb,int W,int H,int k,int reps,std::vector<int16_t>&P,
                   std::vector<int16_t>&O,std::vector<uint16_t>&pk){
    size_t N=(size_t)W*H;
    mkplane(rgb,P.data(),N,k);
    wave_encode_raster<MAP>(P.data(),pk.data(),W,H,k);
    LayoutC LC; LayoutA LA; LayoutB LB;
    if(STREAM==0) LC=make_C(pk.data(),W,H,K::N);
    if(STREAM==4) LC=make_D2(pk.data(),W,H,K::N);
    if(STREAM==5) LC=make_D2R(pk.data(),W,H,K::N);
    if(STREAM==1||STREAM==3) LA=make_A(pk.data(),W,H,K::N);
    if(STREAM==2) LB=make_B(pk.data(),W,H,K::N);
    double best=1e9;
    for(int r=0;r<reps;r++){
        auto t0=clk::now();
        int16_t* o[1]={O.data()}; int kk[1]={k};
        const LayoutC* lc[1]={&LC}; const LayoutA* la[1]={&LA}; const LayoutB* lb[1]={&LB};
        wave_decode<K,MAP,STREAM,1,STORE,ABL>(o,W,H,kk,lc,la,lb);
        best=std::min(best,secs(t0,clk::now()));
    }
    return best;
}
template<class K,int MAP,int STREAM,int STORE>
static double run2(const std::vector<uint8_t>&rgb,int W,int H,int reps,Ctx3& C){
    size_t N=(size_t)W*H;
    for(int w=0;w<2;w++){ mkplane(rgb,C.P[w].data(),N,w); wave_encode_raster<MAP>(C.P[w].data(),C.pk[w].data(),W,H,w); }
    LayoutC LC[2]; LayoutA LA[2]; LayoutB LB[2];
    for(int w=0;w<2;w++){
        if(STREAM==0) LC[w]=make_C(C.pk[w].data(),W,H,K::N);
        if(STREAM==1) LA[w]=make_A(C.pk[w].data(),W,H,K::N);
        if(STREAM==2) LB[w]=make_B(C.pk[w].data(),W,H,K::N);
    }
    double best=1e9;
    for(int r=0;r<reps;r++){
        auto t0=clk::now();
        int16_t* o[2]={C.O[0].data(),C.O[1].data()}; int kk[2]={0,1};
        const LayoutC* lc[2]={&LC[0],&LC[1]}; const LayoutA* la[2]={&LA[0],&LA[1]}; const LayoutB* lb[2]={&LB[0],&LB[1]};
        wave_decode<K,MAP,STREAM,2,STORE>(o,W,H,kk,lc,la,lb);
        best=std::min(best,secs(t0,clk::now()));
    }
    // third plane alone
    best+=run1<K,MAP,STREAM,STORE>(rgb,W,H,2,reps,C.P[0],C.O[0],C.pk[0]);
    return best;
}

int main(int argc,char**argv){
    if(argc<4){fprintf(stderr,"usage: %s groups.csv reps images...\n",argv[0]);return 1;}
    if(!wave_load_old(argv[1])){fprintf(stderr,"bad CSV\n");return 1;}
    wave_init_tab(); wave_init_tabr();
    int reps=atoi(argv[2]);
    const int NV=18;
    const char* names[NV]={"dec32_C","dec32_A","dec32_B2","dec32_D1","dec32_D2",
                           "dec32_C_gather","dec32_D2_gather","dec16_C","dec16_D2","enc32_raster",
                           "abl_C_nomap","abl_C_nostream","abl_D1_nostream","abl_D2_notab","abl_D2_nomap","dec32_D2r","dec32_D2r_gather","abl_D2r_notab"};
    double T[NV]={0}; size_t px=0;
    for(int i=3;i<argc;i++){
        int W,H; auto rgb=readppm(argv[i],W,H); size_t N=(size_t)W*H; px+=N;
        std::vector<int16_t> P(N+64,0),O(N+64,0); std::vector<uint16_t> pk(N+64,0);
        for(int k=0;k<3;k++){
            T[0]+=run1<K512,0,0,3>(rgb,W,H,k,reps,P,O,pk);
            T[1]+=run1<K512,0,1,3>(rgb,W,H,k,reps,P,O,pk);
            T[2]+=run1<K512,0,2,3>(rgb,W,H,k,reps,P,O,pk);
            T[3]+=run1<K512,0,3,3>(rgb,W,H,k,reps,P,O,pk);
            T[4]+=run1<K512,0,4,3>(rgb,W,H,k,reps,P,O,pk);
            T[7]+=run1<K256,0,0,3>(rgb,W,H,k,reps,P,O,pk);
            T[8]+=run1<K256,0,4,3>(rgb,W,H,k,reps,P,O,pk);
            T[10]+=run1<K512,0,0,3,1>(rgb,W,H,k,reps,P,O,pk);
            T[11]+=run1<K512,0,0,3,2>(rgb,W,H,k,reps,P,O,pk);
            T[12]+=run1<K512,0,3,3,2>(rgb,W,H,k,reps,P,O,pk);
            T[13]+=run1<K512,0,4,3,2>(rgb,W,H,k,reps,P,O,pk);
            T[14]+=run1<K512,0,4,3,1>(rgb,W,H,k,reps,P,O,pk);
            T[15]+=run1<K512,0,5,3>(rgb,W,H,k,reps,P,O,pk);
            T[17]+=run1<K512,0,5,3,2>(rgb,W,H,k,reps,P,O,pk);
            T[16]+=run1<K512,1,5,3>(rgb,W,H,k,reps,P,O,pk);
            T[5]+=run1<K512,1,0,3>(rgb,W,H,k,reps,P,O,pk);
            T[6]+=run1<K512,1,4,3>(rgb,W,H,k,reps,P,O,pk);
            mkplane(rgb,P.data(),N,k);
            double best=1e9;
            for(int r=0;r<reps;r++){ auto t0=clk::now(); wave_encode_raster<0>(P.data(),pk.data(),W,H,k);
                best=std::min(best,secs(t0,clk::now())); }
            T[9]+=best;
        }
        { FILE*f=fopen("/proc/self/status","r"); char ln[256];
          while(fgets(ln,sizeof ln,f)) if(!strncmp(ln,"VmHWM",5)) fprintf(stderr,"  %s",ln);
          fclose(f); }
        fprintf(stderr,"  done %s (%dx%d)\n",argv[i],W,H);
    }
    printf("pixels %zu  reps %d\n",px,reps);
    for(int v=0;v<NV;v++) printf("%-18s %.3f ns/px\n",names[v],T[v]*1e9/px);
    return 0;
}

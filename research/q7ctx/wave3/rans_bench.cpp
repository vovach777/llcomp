// rans_bench.cpp - D3: full decode (context + rANS) vs the honest raster-context decoder,
// full encoder (context pass + histogram + model + backwards rANS), size vs zero-order entropy.
// Plane at a time (1 GB RAM). usage: rans_bench groups.csv reps E images...
#include "wave_dec.h"
#include "rans_model.h"
#include <chrono>
#include <string>
#include <malloc.h>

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

struct Acc { double t[32]={0}; double bytes=0, h0=0, esc=0, nsym=0; size_t px=0; };
static Acc A;

// decode-only variants: layout is prepared outside the timer
template<class K,int MAP,int STREAM,int STORE,int ABL,int OPT=0>
static double dec_time(int W,int H,int k,int reps,std::vector<int16_t>&O,
                       const LayoutC* LC,const RansSrc* rs){
    double best=1e9;
    int16_t* out[1]={O.data()}; int kk[1]={k};
    const LayoutC* lc[1]={LC}; const LayoutA* la[1]={nullptr}; const LayoutB* lb[1]={nullptr};
    const RansSrc* rsp[1]={rs};
    for(int r=0;r<reps;r++){
        auto t0=clk::now();
        wave_decode<K,MAP,STREAM,1,STORE,ABL,OPT>(out,W,H,kk,lc,la,lb,rsp);
        best=std::min(best,secs(t0,clk::now()));
    }
    return best;
}

int main(int argc,char**argv){
    if(argc<5){fprintf(stderr,"usage: %s groups.csv reps E images...\n",argv[0]);return 1;}
    if(!wave_load_old(argv[1])){fprintf(stderr,"bad CSV\n");return 1;}
    int reps=atoi(argv[2]), E=atoi(argv[3]);
    wave_init_tab();
    enum { D3, D3_NOESC, D3_NOGATHER, D3_NOSTREAM, D3_NOMAP, C_BASE, D2_BASE, ENC_CTX, ENC_FULL, D3_SKIP, NV };
    const char* names[NV]={"dec_D3","abl_D3_noescape","abl_D3_symgather_to_load","abl_D3_nostream",
                           "abl_D3_nomap","dec_C_plain","dec_D2_stub","enc_context_only","enc_full","dec_D3_skipesc"};
    for(int i=4;i<argc;i++){
        int W,H; auto rgb=readppm(argv[i],W,H); size_t N=(size_t)W*H; A.px+=N;
        std::vector<int16_t> P(N+64,0),O(N+64,0); std::vector<uint16_t> pk(N+64,0);
        wrans::WaveOrder o=wrans::wave_order(W,H,32);
        for(int k=0;k<3;k++){
            mkplane(rgb,P.data(),N,k);
            // ---- encoder: context pass, histogram, model, backwards rANS ----
            double bc=1e9,bf=1e9;
            wrans::Model m; wrans::Block blk; uint64_t hist[8][512];
            for(int r=0;r<reps;r++){
                auto t0=clk::now();
                wave_encode_raster<0>(P.data(),pk.data(),W,H,k);
                bc=std::min(bc,secs(t0,clk::now()));
            }
            for(int r=0;r<reps;r++){
                auto t0=clk::now();
                wave_encode_raster<0>(P.data(),pk.data(),W,H,k);
                wrans::histogram_raster(pk.data(),N,hist);
                wrans::build(m,hist,E,k?512:256);
                o.pack(pk.data());
                wrans::encode(o,m,blk);
                bf=std::min(bf,secs(t0,clk::now()));
            }
            A.t[ENC_CTX]+=bc; A.t[ENC_FULL]+=bf;
            double ebits=wrans::histogram_raster(pk.data(),N,hist);
            A.h0+=ebits/8; A.bytes+=blk.bytes()+m.header_bytes(); A.nsym+=N;
            for(int g=0;g<8;g++) for(int z=E;z<(k?512:256);z++) A.esc+=hist[g][z];
            // ---- decoder variants ----
            LayoutC LC=make_C(pk.data(),W,H,32);
            LayoutC LD2=make_D2(pk.data(),W,H,32);
            RansSrc rs{&m,blk.words.data()+blk.begin};
            A.t[D3]         += dec_time<K512,0,6,3,0>(W,H,k,reps,O,nullptr,&rs);
            A.t[D3_SKIP]    += dec_time<K512,0,6,3,0,1>(W,H,k,reps,O,nullptr,&rs);
            A.t[D3_NOESC]   += dec_time<K512,0,6,3,3>(W,H,k,reps,O,nullptr,&rs);
            A.t[D3_NOGATHER]+= dec_time<K512,0,6,3,4>(W,H,k,reps,O,nullptr,&rs);
            A.t[D3_NOSTREAM]+= dec_time<K512,0,6,3,2>(W,H,k,reps,O,nullptr,&rs);
            A.t[D3_NOMAP]   += dec_time<K512,0,6,3,1>(W,H,k,reps,O,nullptr,&rs);
            A.t[C_BASE]     += dec_time<K512,0,0,3,0>(W,H,k,reps,O,&LC,nullptr);
            A.t[D2_BASE]    += dec_time<K512,0,4,3,0>(W,H,k,reps,O,&LD2,nullptr);
        }
        { FILE*f=fopen("/proc/self/status","r"); char ln[256];
          while(fgets(ln,sizeof ln,f)) if(!strncmp(ln,"VmHWM",5)) fprintf(stderr,"  %s",ln); fclose(f); }
        malloc_trim(0);   // return the previous image heap to the OS: the 12-screen set OOMs otherwise
        fprintf(stderr,"  done %s (%dx%d)\n",argv[i],W,H);
    }
    printf("SCALE %d E %d pixels %zu reps %d\n",wrans::SCALE,E,A.px,reps);
    for(int v=0;v<10;v++) printf("%-26s %.3f ns/px\n",names[v],A.t[v]*1e9/A.px);
    printf("%-26s %.4f bpp\n","size_total",A.bytes*8/A.px);
    printf("%-26s %.4f bpp\n","entropy0_by_group",A.h0*8/A.px);
    printf("%-26s %.4f %%\n","escaped_symbols",A.esc*100/A.nsym);
    printf("%-26s %.2f x\n","decode_over_encode",A.t[D3]/A.t[ENC_FULL]);
    return 0;
}

// rans_test.cpp - full D3 roundtrip: raster encode -> models -> rANS -> vector wave decode.
// usage: rans_test groups.csv E [SCALE ignored] images...   plus built-in crops / empty group
#include "wave_dec.h"
#include "rans_model.h"
#include <string>

static std::vector<uint8_t> readppm(const char*p,int&W,int&H){
    FILE*f=fopen(p,"rb"); if(!f){fprintf(stderr,"no %s\n",p);exit(1);} int mx;
    if(fscanf(f,"P6 %d %d %d",&W,&H,&mx)!=3)exit(1); fgetc(f);
    std::vector<uint8_t> v((size_t)W*H*3);
    if(fread(v.data(),1,v.size(),f)!=v.size())exit(1); fclose(f); return v;
}
static size_t checked=0, bad=0;

template<int ABL,int OPT=0>
static void one(const int16_t* P,int W,int H,int k,int E,bool verbose){
    size_t N=(size_t)W*H;
    std::vector<uint16_t> pk(N+64,0);
    wave_encode_raster<0>(P,pk.data(),W,H,k);
    wrans::WaveOrder o=wrans::wave_order(W,H,32);
    uint64_t hist[8][512]; wrans::histogram(pk.data(),o,hist);
    wrans::Model m; wrans::build(m,hist,E,k?512:256);
    int empty=0; for(int g=0;g<8;g++){ uint64_t s=0; for(int z=0;z<(k?512:256);z++) s+=hist[g][z]; if(!s) empty++; }
    if(empty) printf("  (empty groups: %d)\n",empty);
    wrans::Block blk=wrans::encode(pk.data(),o,m);
    std::vector<int16_t> O(N+64,0);
    int16_t* out[1]={O.data()}; int kk[1]={k};
    const LayoutC* lc[1]={nullptr}; const LayoutA* la[1]={nullptr}; const LayoutB* lb[1]={nullptr};
    RansSrc rs{&m,blk.words.data()+blk.begin}; const RansSrc* rsp[1]={&rs};
    wave_decode<K512,0,6,1,3,ABL,OPT>(out,W,H,kk,lc,la,lb,rsp);
    size_t b=0;
    for(size_t j=0;j<N;j++){ checked++; if(O[j]!=P[j]){ if(b<5) fprintf(stderr,"  MISMATCH %dx%d pl%d j=%zu got %d want %d\n",W,H,k,j,O[j],P[j]); b++; } }
    bad+=b;
    if(verbose) printf("  %dx%d pl%d E=%d n=%d %s bytes=%zu\n",W,H,k,E,m.n,b?"FAIL":"ok",blk.bytes()+m.header_bytes());
}

int main(int argc,char**argv){
    if(argc<3){fprintf(stderr,"usage: %s groups.csv E [images...]\n",argv[0]);return 1;}
    if(!wave_load_old(argv[1])){fprintf(stderr,"bad CSV\n");return 1;}
    int E=atoi(argv[2]);
    // crops + degenerate sizes, deterministic pseudo-image
    const int dims[][2]={{701,333},{63,64},{33,17},{31,1},{1,5},{1,1},{32,32},{64,1},{1,64}};
    uint32_t st=12345;
    auto rnd=[&](){ st^=st<<13; st^=st>>17; st^=st<<5; return st; };
    for(auto&d:dims) for(int mode=0;mode<3;mode++){
        int W=d[0],H=d[1]; size_t N=(size_t)W*H;
        std::vector<int16_t> P(N+64,0);
        for(int k=0;k<3;k++){
            for(size_t j=0;j<N;j++){
                int v = mode==0 ? (int)(rnd()&511) : (mode==1 ? (int)((j%W)*3+(j/W)*5)%512 : 0);
                P[j]=(int16_t)(k==0 ? (v&255) : v-256);   // Y unsigned 8 bit, U/V signed 9 bit
            }
            one<0,0>(P.data(),W,H,k,E,true);
            one<0,1>(P.data(),W,H,k,E,false);
        }
    }
    // empty group: constant image -> almost all symbols land in one group
    {
        int W=129,H=65; size_t N=(size_t)W*H; std::vector<int16_t> P(N+64,7);
        for(int k=0;k<3;k++){ one<0,0>(P.data(),W,H,k,E,true); one<0,1>(P.data(),W,H,k,E,false); }
    }
    for(int i=3;i<argc;i++){
        int W,H; auto rgb=readppm(argv[i],W,H); size_t N=(size_t)W*H;
        std::vector<int16_t> P(N+64,0);
        for(int k=0;k<3;k++){
            for(size_t j=0;j<N;j++){int r=rgb[3*j],g=rgb[3*j+1],b=rgb[3*j+2];
                P[j]= k==0?((r+2*g+b)>>2):(k==1?b-g:r-g);}
            one<0,0>(P.data(),W,H,k,E,false);
            one<0,1>(P.data(),W,H,k,E,false);
        }
        printf("  done %s (%dx%d)\n",argv[i],W,H);
    }
    printf("D3 roundtrip: checked %zu, mismatches %zu\n",checked,bad);
    return bad?1:0;
}

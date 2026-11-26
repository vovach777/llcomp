// wave_test.cpp - bit-exactness of the wavefront decoder against the source planes.
#include "wave_dec.h"
#include <chrono>

static std::vector<uint8_t> readppm(const char*p,int&W,int&H){
    FILE*f=fopen(p,"rb"); if(!f){fprintf(stderr,"no %s\n",p);exit(1);} int mx;
    if(fscanf(f,"P6 %d %d %d",&W,&H,&mx)!=3)exit(1); fgetc(f);
    std::vector<uint8_t> v((size_t)W*H*3);
    if(fread(v.data(),1,v.size(),f)!=v.size())exit(1); fclose(f); return v;
}
static void planes(const std::vector<uint8_t>&rgb,int16_t*P[3],size_t N){
    for(size_t i=0;i<N;i++){int R=rgb[3*i],G=rgb[3*i+1],B=rgb[3*i+2];
        P[0][i]=(R+2*G+B)>>2; P[1][i]=B-G; P[2][i]=R-G;}
}
static long g_bad=0,g_checks=0;

template<class K,int MAP,int STREAM,int STORE=0>
static void check(const char*tag,const int16_t*P[3],int W,int H){
    size_t N=(size_t)W*H;
    std::vector<uint16_t> pk((N+64)*3,0);
    std::vector<int16_t> out((N+64)*3,0);
    for(int k=0;k<3;k++) wave_encode_raster<MAP>(P[k],pk.data()+k*(N+32),W,H,k);
    for(int k=0;k<3;k++){
        const uint16_t* p=pk.data()+k*(N+32);
        LayoutC LC; LayoutA LA; LayoutB LB;
        if(STREAM==0) LC=make_C(p,W,H,K::N);
        if(STREAM==4) LC=make_D2(p,W,H,K::N);
        if(STREAM==5) LC=make_D2R(p,W,H,K::N);
        if(STREAM==1||STREAM==3) LA=make_A(p,W,H,K::N);
        if(STREAM==2) LB=make_B(p,W,H,K::N);
        int16_t* o[1]={out.data()+k*(N+32)}; int kk[1]={k};
        const LayoutC* lc[1]={&LC}; const LayoutA* la[1]={&LA}; const LayoutB* lb[1]={&LB};
        wave_decode<K,MAP,STREAM,1,STORE>(o,W,H,kk,lc,la,lb);
        for(size_t i=0;i<N;i++){
            g_checks++;
            if(o[0][i]!=P[k][i]){
                if(g_bad<10) printf("MISMATCH %s k=%d %zux%zu got %d want %d\n",tag,k,i%W,i/W,o[0][i],P[k][i]);
                g_bad++;
            }
        }
    }
}
template<class K,int MAP,int STREAM>
static void check2(const char*tag,const int16_t*P[3],int W,int H){
    size_t N=(size_t)W*H;
    std::vector<uint16_t> pk((N+64)*3,0);
    std::vector<int16_t> out((N+64)*3,0);
    for(int k=0;k<3;k++) wave_encode_raster<MAP>(P[k],pk.data()+k*(N+32),W,H,k);
    for(int pair=0;pair<2;pair++){
        int ks[2]={pair==0?0:2, pair==0?1:2};
        int16_t* o[2]; const LayoutC* lc[2]; const LayoutA* la[2]; const LayoutB* lb[2];
        LayoutC LC[2]; LayoutA LA[2]; LayoutB LB[2];
        for(int w=0;w<2;w++){
            const uint16_t* p=pk.data()+ks[w]*(N+32);
            if(STREAM==0) LC[w]=make_C(p,W,H,K::N);
            if(STREAM==4) LC[w]=make_D2(p,W,H,K::N);
            if(STREAM==1||STREAM==3) LA[w]=make_A(p,W,H,K::N);
            if(STREAM==2) LB[w]=make_B(p,W,H,K::N);
            o[w]=out.data()+ks[w]*(N+32); lc[w]=&LC[w]; la[w]=&LA[w]; lb[w]=&LB[w];
        }
        wave_decode<K,MAP,STREAM,2>(o,W,H,ks,lc,la,lb);
        for(int w=0;w<2;w++)for(size_t i=0;i<N;i++){
            g_checks++;
            if(o[w][i]!=P[ks[w]][i]){ if(g_bad<10) printf("MISMATCH %s k=%d %zux%zu\n",tag,ks[w],i%W,i/W); g_bad++; }
        }
    }
}

static void run_all(const char*name,const std::vector<uint8_t>&rgb,int W,int H){
    size_t N=(size_t)W*H;
    std::vector<int16_t> buf((N+64)*3,0);
    const int16_t* P[3]={buf.data(),buf.data()+N+32,buf.data()+2*(N+32)};
    planes(rgb,(int16_t**)P,N);
    long before=g_bad;
    check<K512,0,0>("32/2stage/C",P,W,H);
    check<K512,0,3,3>("32/2stage/D1/tr",P,W,H);
    check<K512,0,4,3>("32/2stage/D2/tr",P,W,H);
    check<K512,0,5,3>("32/2stage/D2r/tr",P,W,H);
    check<K512,1,5,3>("32/gather/D2r/tr",P,W,H);
    check<K512,1,4,3>("32/gather/D2/tr",P,W,H);
    check<K256,0,3,3>("16/2stage/D1/tr",P,W,H);
    check<K256,0,4,3>("16/2stage/D2/tr",P,W,H);
    check<K512,0,0,3>("32/2stage/C/tr",P,W,H);
    check<K512,0,1,3>("32/2stage/A/tr",P,W,H);
    check<K512,0,2,3>("32/2stage/B/tr",P,W,H);
    check<K256,0,0,3>("16/2stage/C/tr",P,W,H);
    check<K256,0,1,3>("16/2stage/A/tr",P,W,H);
    check<K512,1,0,3>("32/gather/C/tr",P,W,H);
    check<K256,1,0,3>("16/gather/C/tr",P,W,H);
    check<K512,0,1>("32/2stage/A",P,W,H);
    check<K512,0,2>("32/2stage/B",P,W,H);
    check<K512,1,0>("32/gather/C",P,W,H);
    check<K512,1,1>("32/gather/A",P,W,H);
    check<K256,0,0>("16/2stage/C",P,W,H);
    check<K256,0,1>("16/2stage/A",P,W,H);
    check<K256,1,0>("16/gather/C",P,W,H);
    check2<K512,0,0>("32/2stage/C x2",P,W,H);
    check2<K512,0,1>("32/2stage/A x2",P,W,H);
    printf("%-22s %5dx%-5d  %s\n",name,W,H,g_bad==before?"OK":"FAILED");
}

int main(int argc,char**argv){
    if(argc<3){fprintf(stderr,"usage: %s groups.csv image.ppm [more.ppm]\n",argv[0]);return 1;}
    if(!wave_load_old(argv[1])){fprintf(stderr,"bad CSV\n");return 1;}
    wave_init_tab(); wave_init_tabr();
    int W,H;
    auto rgb=readppm(argv[2],W,H);
    // odd / edge crops, including H not a multiple of the band height
    struct Crop{int w,h;};
    Crop crops[]={{701,333},{63,64},{33,17},{31,1},{1,5},{100,70},{64,1},{1,1},{2,2},{777,65}};
    for(auto c:crops){
        if(c.w>W||c.h>H) continue;
        std::vector<uint8_t> sub((size_t)c.w*c.h*3);
        for(int y=0;y<c.h;y++) memcpy(sub.data()+(size_t)y*c.w*3,rgb.data()+((size_t)y*W)*3,(size_t)c.w*3);
        char nm[64]; snprintf(nm,sizeof nm,"crop %dx%d",c.w,c.h);
        run_all(nm,sub,c.w,c.h);
    }
    for(int i=2;i<argc;i++){ int w,h; auto im=readppm(argv[i],w,h); run_all(argv[i],im,w,h); }
    printf("TOTAL: %ld checks, %ld mismatches\n",g_checks,g_bad);
    return g_bad?2:0;
}

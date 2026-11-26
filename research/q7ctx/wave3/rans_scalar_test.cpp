// scalar rANS layer roundtrip + size, no SIMD. usage: rans_scalar_test groups.csv E images...
#include "wave_dec.h"
#include "rans_model.h"
static std::vector<uint8_t> readppm(const char*p,int&W,int&H){
    FILE*f=fopen(p,"rb"); if(!f){fprintf(stderr,"no %s\n",p);exit(1);} int mx;
    if(fscanf(f,"P6 %d %d %d",&W,&H,&mx)!=3)exit(1); fgetc(f);
    std::vector<uint8_t> v((size_t)W*H*3);
    if(fread(v.data(),1,v.size(),f)!=v.size())exit(1); fclose(f); return v;
}
int main(int argc,char**argv){
    if(argc<4){fprintf(stderr,"usage: %s groups.csv E images...\n",argv[0]);return 1;}
    if(!wave_load_old(argv[1])){fprintf(stderr,"bad CSV\n");return 1;}
    int E=atoi(argv[2]);
    size_t tot=0,bad=0; double bytes=0,ent=0;
    for(int i=3;i<argc;i++){
        int W,H; auto rgb=readppm(argv[i],W,H); size_t N=(size_t)W*H;
        std::vector<int16_t> P(N+64,0); std::vector<uint16_t> pk(N+64,0);
        wrans::WaveOrder o=wrans::wave_order(W,H,32);
        for(int k=0;k<3;k++){
            for(size_t j=0;j<N;j++){int r=rgb[3*j],g=rgb[3*j+1],b=rgb[3*j+2];
                P[j]= k==0?((r+2*g+b)>>2):(k==1?b-g:r-g);}
            wave_encode_raster<0>(P.data(),pk.data(),W,H,k);
            uint64_t hist[8][512]; double ebits=wrans::histogram(pk.data(),o,hist);
            wrans::Model m; wrans::build(m,hist,E,k?512:256);
            wrans::Block blk=wrans::encode(pk.data(),o,m);
            std::vector<uint8_t> grp(o.idx.size()); std::vector<uint16_t> zo(o.idx.size(),0);
            for(size_t t=0;t<o.idx.size();t++) grp[t]=(uint8_t)(pk[o.idx[t]]&7);
            wrans::decode_ref(blk,m,o,grp.data(),zo.data());
            for(size_t t=0;t<o.idx.size();t++){ tot++; if(zo[t]!=(pk[o.idx[t]]>>4)) bad++; }
            bytes+=blk.bytes()+m.header_bytes(); ent+=ebits/8;
            printf("%s pl%d %dx%d E=%d n=%d bytes=%zu hdr=%zu bpp=%.4f H0=%.4f\n",
                   argv[i],k,W,H,E,m.n,blk.bytes(),m.header_bytes(),
                   (blk.bytes()+m.header_bytes())*8.0/N, ebits/N);
        }
    }
    printf("checked %zu mismatches %zu | total bpp %.4f vs H0 %.4f\n",tot,bad,bytes*8/tot,ent*8/tot);
    return bad?1:0;
}

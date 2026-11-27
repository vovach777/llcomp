// transform-only speed: RCT + forward 5/3 (all levels) and inverse 5/3 + inverse RCT, no entropy, no context.
#define PYR53_NO_MAIN
#include "pyr53.cpp"
int main(int argc,char**argv){
  for(int a=1;a<argc;a++){
    FILE*fp=fopen(argv[a],"rb"); int W,H,mx; if(!fp||fscanf(fp,"P6 %d %d %d",&W,&H,&mx)!=3) continue; fgetc(fp);
    std::vector<uint8_t> rgb((size_t)W*H*3),out(rgb.size()); if(fread(rgb.data(),1,rgb.size(),fp)!=rgb.size()) return 1; fclose(fp);
    Ctx c=levels(W,H); std::vector<Plane> pl(3,Plane((size_t)W*H)); std::vector<int32_t> tmp; size_t N=(size_t)W*H;
    double bf=1e9,bi=1e9,brf=1e9,bri=1e9,bxf=1e9,bxi=1e9;
    for(int r=0;r<7;r++){
      double t0=now();
      for(size_t i=0;i<N;i++){ int R=rgb[3*i],G=rgb[3*i+1],B=rgb[3*i+2]; pl[0][i]=(R+2*G+B)>>2; pl[1][i]=B-G; pl[2][i]=R-G; }
      double t1=now();
      for(auto&P:pl) for(int l=0;l<c.L;l++) fwd2(P.data(),W,c.lw[l],c.lh[l],tmp);
      double t2=now();
      for(auto&P:pl) for(int l=c.L-1;l>=0;l--) inv2(P.data(),W,c.lw[l],c.lh[l],tmp);
      double t3=now();
      for(size_t i=0;i<N;i++){ int Y=pl[0][i],U=pl[1][i],V=pl[2][i]; int G=Y-((U+V)>>2); out[3*i]=V+G; out[3*i+1]=G; out[3*i+2]=U+G; }
      double t4=now();
      brf=std::min(brf,t1-t0); bxf=std::min(bxf,t2-t1); bxi=std::min(bxi,t3-t2); bri=std::min(bri,t4-t3);
      bf=std::min(bf,t2-t0); bi=std::min(bi,t4-t2);
    }
    bool ok=out==rgb; double mp=N/1e6;
    printf("%-22s %dx%d L=%d ok=%d | вперёд: RCT %.1f + 5/3 %.1f ms = %.0f MP/s (%.0f MB/s) | назад: 5/3 %.1f + RCT %.1f ms = %.0f MP/s (%.0f MB/s)\n",
      strrchr(argv[a],'/')?strrchr(argv[a],'/')+1:argv[a],W,H,c.L,ok,brf*1e3,bxf*1e3,mp/bf,3*mp/bf,bxi*1e3,bri*1e3,mp/bi,3*mp/bi);
  }
}

// pyr53.cpp - lossless pyramid codec prototype: RCT + multi-level integer 5/3 lifting (as JPEG 2000 reversible),
// coded top-down (coarsest first). Each detail coefficient picks one of 16 tables by a context built from already
// decoded neighbours (left, up, up-left, up-right in its subband) and its parent (same subband, one level coarser).
// Tables are shared by all levels and orientations ("table by scale"). Symbol = min(zigzag,15); 15 = escape with a
// Rice tail (k per table). LL is coded with MED + the same kind of context. Entropy coder: static rANS, 12-bit freqs.
// build: g++ -O3 -march=native -std=c++17 pyr53.cpp -o pyr53     usage: pyr53 img.ppm [img.ppm ...]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>

typedef std::vector<int32_t> Plane;
static inline int zz(int e){return e>=0?2*e:-2*e-1;}
static inline int unzz(int z){return (z&1)?-((z+1)>>1):(z>>1);}
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}

// ---------------------------------------------------------------- 5/3 lifting (symmetric extension)
// 1-D on n samples in x[] (stride 1), result: L in t[0..ne), H in t[ne..n)
static void fwd1(const int32_t*x,int32_t*t,int n){
    if(n<2){ if(n==1) t[0]=x[0]; return; }
    int ne=(n+1)/2, no=n/2; int32_t*s=t,*d=t+ne;
    for(int i=0;i<no;i++){ int a=x[2*i], b=(2*i+2<n)?x[2*i+2]:x[2*i]; d[i]=x[2*i+1]-((a+b)>>1); }
    for(int i=0;i<ne;i++){ int dl=d[i>0?i-1:0], dc=d[i<no?i:no-1]; s[i]=x[2*i]+((dl+dc+2)>>2); }
}
static void inv1(const int32_t*t,int32_t*x,int n){
    if(n<2){ if(n==1) x[0]=t[0]; return; }
    int ne=(n+1)/2, no=n/2; const int32_t*s=t,*d=t+ne;
    for(int i=0;i<ne;i++){ int dl=d[i>0?i-1:0], dc=d[i<no?i:no-1]; x[2*i]=s[i]-((dl+dc+2)>>2); }
    for(int i=0;i<no;i++){ int a=x[2*i], b=(2*i+2<n)?x[2*i+2]:x[2*i]; x[2*i+1]=d[i]+((a+b)>>1); }
}
// 2-D one level on the top-left w x h region of a plane with row stride W. Rows: per row. Columns: done on whole
// rows at once (vector-friendly): even/odd rows -> predict -> update, then rows rearranged into top/bottom halves.
static void fwd2(int32_t*P,int W,int w,int h,std::vector<int32_t>&tmp){
    tmp.resize((size_t)std::max(w,h)*std::max(w,1));
    std::vector<int32_t> line(w);
    for(int y=0;y<h;y++){ fwd1(P+(size_t)y*W,line.data(),w); memcpy(P+(size_t)y*W,line.data(),w*4); }
    if(h<2) return;
    int ne=(h+1)/2, no=h/2; auto R=[&](int y){return P+(size_t)y*W;};
    int32_t*S=tmp.data(), *D=tmp.data()+(size_t)ne*w;    // ne rows of s, no rows of d
    for(int i=0;i<no;i++){ const int32_t*a=R(2*i),*b=R(2*i+2<h?2*i+2:2*i),*o=R(2*i+1); int32_t*d=D+(size_t)i*w;
        for(int x=0;x<w;x++) d[x]=o[x]-((a[x]+b[x])>>1); }
    for(int i=0;i<ne;i++){ const int32_t*dl=D+(size_t)(i>0?i-1:0)*w,*dc=D+(size_t)(i<no?i:no-1)*w,*e=R(2*i); int32_t*s=S+(size_t)i*w;
        for(int x=0;x<w;x++) s[x]=e[x]+((dl[x]+dc[x]+2)>>2); }
    for(int y=0;y<h;y++) memcpy(R(y),tmp.data()+(size_t)y*w,w*4);   // S rows then D rows, contiguous in tmp
}
static void inv2(int32_t*P,int W,int w,int h,std::vector<int32_t>&tmp){
    if(h>=2){
        tmp.resize((size_t)h*w);
        int ne=(h+1)/2, no=h/2; auto R=[&](int y){return P+(size_t)y*W;};
        for(int y=0;y<h;y++) memcpy(tmp.data()+(size_t)y*w,R(y),w*4);
        const int32_t*S=tmp.data(),*D=tmp.data()+(size_t)ne*w;
        for(int i=0;i<ne;i++){ const int32_t*dl=D+(size_t)(i>0?i-1:0)*w,*dc=D+(size_t)(i<no?i:no-1)*w,*s=S+(size_t)i*w; int32_t*e=R(2*i);
            for(int x=0;x<w;x++) e[x]=s[x]-((dl[x]+dc[x]+2)>>2); }
        for(int i=0;i<no;i++){ const int32_t*a=R(2*i),*b=R(2*i+2<h?2*i+2:2*i); const int32_t*d=D+(size_t)i*w; int32_t*o=R(2*i+1);
            for(int x=0;x<w;x++) o[x]=d[x]+((a[x]+b[x])>>1); }
    }
    std::vector<int32_t> line(w);
    for(int y=0;y<h;y++){ inv1(P+(size_t)y*W,line.data(),w); memcpy(P+(size_t)y*W,line.data(),w*4); }
}

// ---------------------------------------------------------------- context
// class of an activity value: ~1.5 classes per octave, 16 classes
static uint8_t CLS[4096];
static double CPO=2.0, CSC=0.75; static int NCLS=20;   // classes per octave, activity scale, number of classes
static void init_cls(){ for(int a=0;a<4096;a++){ double c=std::floor(CPO*std::log2(1.0+a*CSC)); CLS[a]=(uint8_t)std::min((double)NCLS-1,c);} }
static inline int cls_of(int a){ return CLS[a<4095?a:4095]; }
// number of tables actually used per set (classes 0..15 are merged evenly): detail sets, LL sets
static int NGD=20, NGL=1;   // LL needs 1 table per set (2: within 0.04%); details need all 16 (12: +0.1..0.7%, 8: +1..1.6%)
static int WL=2,WU=2,WD=1,WP=1,WS=6;
static int CTX2D=0, CTX2D_L=8, CTX2D_P=4;
static inline int merge(int c,int n){ return c*n/NCLS; }

// ---------------------------------------------------------------- rANS (ryg rans_byte style), 12-bit
static const int PB=12; static const uint32_t PT=1u<<PB, RL=1u<<23;
struct Table{ uint16_t f[16], c[17]; uint8_t k; uint8_t sym_of[PT]; };
static void build(Table&T,const uint64_t*h,uint8_t k){
    uint64_t tot=0; for(int s=0;s<16;s++) tot+=h[s];
    int f[16]; int sum=0;
    if(!tot){ for(int s=0;s<16;s++) f[s]=PT/16; sum=PT; }
    else{ for(int s=0;s<16;s++){ f[s]=h[s]? std::max<int>(1,(int)((double)h[s]*PT/tot)) : 0; sum+=f[s]; }
        while(sum!=(int)PT){ int b=0; for(int s=1;s<16;s++) if(f[s]>f[b]) b=s; int dlt=(int)PT-sum; int step= dlt>0?std::min(dlt,1+f[b]/16):std::max(dlt,-(f[b]-1)/2>-1?-1:-(f[b]-1)/2); if(step==0) step=dlt>0?1:-1; f[b]+=step; sum+=step; } }
    T.c[0]=0; for(int s=0;s<16;s++){ T.f[s]=f[s]; T.c[s+1]=T.c[s]+f[s]; }
    for(int s=0;s<16;s++) for(uint32_t j=T.c[s];j<T.c[s+1];j++) T.sym_of[j]=s;
    T.k=k;
}
struct BitW{ std::vector<uint8_t> b; uint64_t acc=0; int n=0;
    void put(uint32_t v,int bits){ acc|=(uint64_t)v<<n; n+=bits; while(n>=8){ b.push_back(acc&255); acc>>=8; n-=8; } }
    void flush(){ if(n) b.push_back(acc&255); acc=0; n=0; } };
struct BitR{ const uint8_t*p; size_t n,i=0; uint64_t acc=0; int k=0;
    uint32_t get(int bits){ while(k<bits){ acc|=(uint64_t)(i<n?p[i]:0)<<k; i++; k+=8; } uint32_t v=acc&((1ull<<bits)-1); acc>>=bits; k-=bits; return v; } };
static void rice_put(BitW&w,uint32_t v,int k){ uint32_t q=v>>k; if(q<20){ w.put((1u<<q)-1,q+1); /* q ones then 0 */ if(k) w.put(v&((1u<<k)-1),k);} else { w.put((1u<<20)-1,20); w.put(0,1); w.put(v,16);} }
// q ones followed by a zero: put((1<<q)-1, q+1) writes q ones and one zero (LSB first)
static uint32_t rice_get(BitR&r,int k){ uint32_t q=0; while(r.get(1)) q++; if(q>=20){ return r.get(16);} return (q<<k)|(k?r.get(k):0); }


// PALIC1 histogram packing: frequencies add up to 2^12; each one is a 1-bit flag "is zero", then, if non-zero,
// the value in just enough bits to hold what is left; the list stops when nothing is left, the last symbol takes
// the remainder and is never sent.
static inline int bitw(uint32_t v){ int n=0; while(v>>n) n++; return n; }
static void put_hist(BitW&w,const Table&T){
    uint32_t left=PT;
    for(int i=0;i<15 && left;i++){ uint32_t f=T.f[i]; w.put(f==0,1); if(f) w.put(f,bitw(left)); left-=f; }
}
static void get_hist(BitR&r,Table&T){
    uint32_t left=PT; T.c[0]=0;
    for(int i=0;i<15;i++){ uint32_t f=0; if(left && !r.get(1)) f=r.get(bitw(left)); T.f[i]=f; T.c[i+1]=T.c[i]+f; left-=f; }
    T.f[15]=left; T.c[16]=PT;
    for(int i=0;i<16;i++) for(uint32_t j=T.c[i];j<T.c[i+1];j++) T.sym_of[j]=i;
}


// ---------------------------------------------------------------- FSE / tANS, L = 2^12 states (same normalised freqs)
static int CODER=0;   // 0 rANS, 1 FSE
struct Fse{ uint8_t sym[PT], nb[PT]; uint16_t base[PT]; uint16_t enc[PT]; };   // enc[c[s]+i] = state (minus L) of i-th slot of s
static void fse_build(Fse&F,const Table&T){
    uint32_t pos=0, step=(PT>>1)+(PT>>3)+3; uint16_t occ[16]={};
    for(int s=0;s<16;s++) for(uint32_t i=0;i<T.f[s];i++){ F.sym[pos]=s; pos=(pos+step)&(PT-1); }
    for(uint32_t u=0;u<PT;u++){ int s=F.sym[u]; uint32_t y=T.f[s]+occ[s]; F.enc[T.c[s]+occ[s]]=(uint16_t)u; occ[s]++;
        int nb=PB-(31-__builtin_clz(y)); F.nb[u]=nb; F.base[u]=(uint16_t)((y<<nb)-PT); }
}

// ---------------------------------------------------------------- codec
struct Sym{ uint8_t g,s; };
static const int NG=32;   // table slots per set (NCLS used)
// 4 sets: Y detail, Y LL, chroma detail, chroma LL
struct Ctx{ int W,H,L; std::vector<int> lw,lh; };   // level sizes: region at level l (0 = full)
static Ctx levels(int W,int H){ Ctx c; c.W=W;c.H=H; c.lw.push_back(W); c.lh.push_back(H);
    while(std::min(c.lw.back(),c.lh.back())>64 && (int)c.lw.size()<7){ c.lw.push_back((c.lw.back()+1)/2); c.lh.push_back((c.lh.back()+1)/2); }
    c.L=(int)c.lw.size()-1; return c; }

// visit order (identical in encoder and decoder): LL of level L, then for l=L..1 subbands HL, LH, HH (raster).
// callback(set, x, y, ctxclass, value-ref)
static int BASE=0;   // 1: no context, one table per subband plane (LL of each colour plane, every LH/HL/HH of every level)
template<class F> static void walk(Plane&P,const Ctx&c,int k,F&&f){
    int chroma=k>0;
    int W=c.W; int Lw=c.lw[c.L], Lh=c.lh[c.L];
    int setLL=chroma?3:1, setD=(chroma && !getenv("SHARED"))?2:0;
    if(BASE){ setLL=setD=k; }
    // LL: MED, context from |e| of left/up/up-right neighbours (residuals kept in E)
    std::vector<int32_t> E((size_t)Lw*Lh,0);
    for(int y=0;y<Lh;y++) for(int x=0;x<Lw;x++){
        int32_t*p=&P[(size_t)y*W+x];
        int a= x? p[-1] : (y? p[-W]:0), b= y? p[-W] : a, cc= (x&&y)? p[-W-1] : b;
        int pr = cc>=std::max(a,b)? std::min(a,b) : cc<=std::min(a,b)? std::max(a,b) : a+b-cc;
        int ea= x? std::abs(E[(size_t)y*Lw+x-1]):0, eb= y? std::abs(E[(size_t)(y-1)*Lw+x]):0, ec= (y&&x+1<Lw)? std::abs(E[(size_t)(y-1)*Lw+x+1]):0;
        int act= ea+eb+(ec>>1) + (std::abs(a-cc)+std::abs(b-cc))/2;
        int e=f(setLL,BASE?0:merge(cls_of(act),NGL),p,pr);
        E[(size_t)y*Lw+x]=e;
    }
    for(int l=c.L;l>=1;l--){
        int w=c.lw[l-1], h=c.lh[l-1], cw=(w+1)/2, ch=(h+1)/2;
        // subband origins/sizes at this level; parent subband at level l+1 (if any)
        int pw= l<c.L? c.lw[l]:0, ph= l<c.L? c.lh[l]:0, pcw=(pw+1)/2, pch=(ph+1)/2;
        for(int b=0;b<3;b++){
            int x0= b==1?0:cw, y0= b==0?0:ch, bw= b==1?cw:w-cw, bh= b==0?ch:h-ch;     // b0=HL, b1=LH, b2=HH
            int px0= b==1?0:pcw, py0= b==0?0:pch, pbw= b==1?pcw:pw-pcw, pbh= b==0?pch:ph-pch;
            for(int y=0;y<bh;y++){
                int32_t*row=&P[(size_t)(y0+y)*W+x0]; const int32_t*up= y? row-W : nullptr;
                const int32_t*prow= (l<c.L && pbh>0)? &P[(size_t)(py0+std::min(y>>1,pbh-1))*W+px0] : nullptr;
                for(int x=0;x<bw;x++){
                    int lft= x? std::abs(row[x-1]):0, u= up? std::abs(up[x]):0, ul= (up&&x)? std::abs(up[x-1]):0, ur=(up&&x+1<bw)? std::abs(up[x+1]):0;
                    int par= prow? std::abs(prow[std::min(x>>1,pbw-1)]) : (u+lft);
                    if(BASE){ f(setD,1+(c.L-l)*3+b,&row[x],0); continue; }
                    if(CTX2D){ int loc=(2*lft+2*u+ul+ur+3)/6; int cl=std::min(CTX2D_L-1,CLS[std::min(loc,4095)]*CTX2D_L/NCLS);
                        int cp=std::min(CTX2D_P-1,CLS[std::min(par,4095)]*CTX2D_P/NCLS); f(setD,cl*CTX2D_P+cp,&row[x],0); }
                    else { int act= (WL*lft+WU*u+WD*(ul+ur)+WP*par+WS/2)/WS; f(setD,merge(cls_of(act),NGD),&row[x],0); }
                }
            }
        }
    }
}

struct Stream{ std::vector<uint8_t> hdr, rans, bits; size_t total() const { return hdr.size()+rans.size()+bits.size(); } };

static Stream encode(std::vector<Plane>&pl,int W,int H,double&t_xf,double&t_ent){
    Ctx c=levels(W,H); std::vector<int32_t> tmp;
    double t0=now();
    for(auto&P:pl) for(int l=0;l<c.L;l++) fwd2(P.data(),W,c.lw[l],c.lh[l],tmp);
    t_xf=now()-t0; t0=now();
    // pass 1: symbols
    std::vector<Sym> syms; syms.reserve((size_t)W*H*3); std::vector<uint32_t> tails; tails.reserve(1<<16);
    uint64_t hist[4][NG][16]={}; std::vector<uint32_t> tailv[4][NG];
    for(int k=0;k<3;k++){
        walk(pl[k],c,k,[&](int set,int g,int32_t*p,int pr)->int{
            int e=*p-pr; int z=zz(e); int s=z<15?z:15; syms.push_back({(uint8_t)(set*NG+g),(uint8_t)s}); hist[set][g][s]++;
            if(s==15){ tailv[set][g].push_back(z-15); tails.push_back(z-15); } return e; });
    }
    // tables + Rice k per table (best by tail histogram)
    static Table T[4*NG]; Stream st;
    auto put16=[&](uint16_t v){ st.hdr.push_back(v&255); st.hdr.push_back(v>>8); };
    st.hdr.resize(8); memcpy(&st.hdr[0],&W,4); memcpy(&st.hdr[4],&H,4); BitW hb;
    for(int s=0;s<4;s++) for(int g=0;g<NG;g++){
        uint64_t n=0; for(int i=0;i<16;i++) n+=hist[s][g][i];
        int bk=0; if(!tailv[s][g].empty()){ uint64_t best=~0ull; for(int k=0;k<12;k++){ uint64_t b=0; for(uint32_t v:tailv[s][g]) b+= (v>>k)<20? (v>>k)+1+k : 37; if(b<best){best=b;bk=k;} } }
        build(T[s*NG+g],hist[s][g],bk);
        hb.put(n?1:0,1); if(n){ put_hist(hb,T[s*NG+g]); hb.put(bk,4);} }
    hb.flush(); st.hdr.insert(st.hdr.end(),hb.b.begin(),hb.b.end());
    // tails in coding order (bit stream, forward)
    BitW bw; size_t ti=0;
    for(auto&sy:syms) if(sy.s==15) rice_put(bw,tails[ti++],T[sy.g].k);
    bw.flush(); st.bits=std::move(bw.b);
    if(CODER==0){   // rANS backwards
    std::vector<uint8_t> out(syms.size()*2+16); uint8_t*ptr=out.data()+out.size(); uint32_t x=RL;
    for(size_t i=syms.size();i-->0;){ const Table&t=T[syms[i].g]; uint32_t f=t.f[syms[i].s], cs=t.c[syms[i].s];
        uint32_t xmax=((RL>>PB)<<8)*f; while(x>=xmax){ *--ptr=x&255; x>>=8; } x=((x/f)<<PB)+(x%f)+cs; }
    ptr-=4; memcpy(ptr,&x,4);
    st.rans.assign(ptr,out.data()+out.size());
    } else {        // FSE: symbols backwards, bit chunks reversed into a forward stream
    static Fse F[4*NG]; for(int i=0;i<4*NG;i++) if(T[i].c[16]) fse_build(F[i],T[i]);
    std::vector<uint32_t> em; em.reserve(syms.size()); uint32_t x=PT;   // state in [L,2L)
    for(size_t i=syms.size();i-->0;){ const Table&t=T[syms[i].g]; int sy=syms[i].s; uint32_t ns=t.f[sy];
        int nb=0; while((x>>nb)>=2*ns) nb++; em.push_back(((x&((1u<<nb)-1))<<4)|nb); x=PT+F[syms[i].g].enc[t.c[sy]+(x>>nb)-ns]; }
    BitW fw; fw.put(x-PT,PB); for(size_t i=em.size();i-->0;) fw.put(em[i]>>4,em[i]&15); fw.flush(); st.rans=std::move(fw.b);
    }
    t_ent=now()-t0;
    return st;
}

static std::vector<Plane> decode(const Stream&st,double&t_xf,double&t_ent){
    int W,H; memcpy(&W,&st.hdr[0],4); memcpy(&H,&st.hdr[4],4); Ctx c=levels(W,H);
    double t0=now();
    static Table T[4*NG]; size_t hp=8;
    BitR hr{st.hdr.data()+hp,st.hdr.size()-hp};
    for(int s=0;s<4*NG;s++){ int present=hr.get(1); uint64_t h[16]={};
        if(present){ get_hist(hr,T[s]); T[s].k=hr.get(4); }
        else build(T[s],h,0); }
    BitR br{st.bits.data(),st.bits.size()};
    std::vector<Plane> pl(3,Plane((size_t)W*H,0));
    if(CODER==0){
    const uint8_t*p=st.rans.data(); uint32_t x; memcpy(&x,p,4); p+=4;
    for(int k=0;k<3;k++){
        walk(pl[k],c,k,[&](int set,int g,int32_t*v,int pr)->int{
            const Table&t=T[set*NG+g]; uint32_t m=x&(PT-1); int s=t.sym_of[m];
            x=t.f[s]*(x>>PB)+m-t.c[s]; while(x<RL){ x=(x<<8)|*p++; }
            int z= s<15? s : 15+(int)rice_get(br,t.k);
            int e=unzz(z); *v=pr+e; return e; });
    }
    } else {
    static Fse F[4*NG]; for(int i=0;i<4*NG;i++) if(T[i].c[16]) fse_build(F[i],T[i]);
    BitR fr{st.rans.data(),st.rans.size()}; uint32_t u=fr.get(PB);   // state minus L
    for(int k=0;k<3;k++){
        walk(pl[k],c,k,[&](int set,int g,int32_t*v,int pr)->int{
            const Fse&f=F[set*NG+g]; int s=f.sym[u]; int nb=f.nb[u]; u=f.base[u]+(nb?fr.get(nb):0);
            int z= s<15? s : 15+(int)rice_get(br,T[set*NG+g].k);
            int e=unzz(z); *v=pr+e; return e; });
    }
    }
    t_ent=now()-t0; t0=now();
    std::vector<int32_t> tmp;
    for(auto&P:pl) for(int l=c.L-1;l>=0;l--) inv2(P.data(),W,c.lw[l],c.lh[l],tmp);
    t_xf=now()-t0;
    return pl;
}

int main(int argc,char**argv){
    if(getenv("CPO")) CPO=atof(getenv("CPO")); if(getenv("CSC")) CSC=atof(getenv("CSC")); if(getenv("NCLS")) NCLS=atoi(getenv("NCLS")); NGD=NCLS;
    if(getenv("CTX2D")){ CTX2D=1; CTX2D_L=atoi(getenv("CTX2D")); CTX2D_P=getenv("CTXP")?atoi(getenv("CTXP")):4; }
    if(getenv("WTS")){ sscanf(getenv("WTS"),"%d,%d,%d,%d",&WL,&WU,&WD,&WP); WS=WL+WU+2*WD+WP; }
    if(getenv("BASE")) BASE=1; if(getenv("FSE")) CODER=1;
    init_cls(); if(getenv("NGD")) NGD=atoi(getenv("NGD")); if(getenv("NGL")) NGL=atoi(getenv("NGL"));
    double tot_raw=0,tot_out=0;
    for(int a=1;a<argc;a++){
        FILE*fp=fopen(argv[a],"rb"); int W,H,mx; if(!fp||fscanf(fp,"P6 %d %d %d",&W,&H,&mx)!=3){ fprintf(stderr,"bad %s\n",argv[a]); continue; } fgetc(fp);
        std::vector<uint8_t> rgb((size_t)W*H*3); if(fread(rgb.data(),1,rgb.size(),fp)!=rgb.size()) return 1; fclose(fp);
        std::vector<Plane> pl(3,Plane((size_t)W*H));
        for(size_t i=0;i<(size_t)W*H;i++){ int R=rgb[3*i],G=rgb[3*i+1],B=rgb[3*i+2]; pl[0][i]=(R+2*G+B)>>2; pl[1][i]=B-G; pl[2][i]=R-G; }   // RCT (JPEG 2000)
        std::vector<Plane> orig=pl;
        double exf,een,dxf,den;
        Stream st=encode(pl,W,H,exf,een);
        std::vector<Plane> dec=decode(st,dxf,den);
        bool ok=true; for(int k=0;k<3;k++) ok&= dec[k]==orig[k];
        double mp=(double)W*H/1e6;
        printf("%-40s %dx%d  %9zu bytes  %.3f bpp  hdr %zu  ok=%d | enc: xf %.1f ms, ctx+ent %.1f ms (%.1f MP/s) | dec: ctx+ent %.1f ms, xf %.1f ms (%.1f MP/s)\n",
            argv[a],W,H,st.total(),8.0*st.total()/(W*H),st.hdr.size(),ok,exf*1e3,een*1e3,mp/(exf+een),den*1e3,dxf*1e3,mp/(den+dxf));
        tot_raw+=W*H*3; tot_out+=st.total();
    }
    if(argc>2) printf("TOTAL %.0f -> %.0f bytes, %.3f bpp\n",tot_raw,tot_out,8*tot_out/(tot_raw/3));
}

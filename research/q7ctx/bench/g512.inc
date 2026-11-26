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

static void encode_plane_g512(const int16_t*__restrict P,uint16_t*__restrict out,int W,int H,int k){
    const int t=k?1:0; const uint8_t*GP=argon::G_padded[t], nb=k?9:8, sw=16-nb;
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
            __m512i cell=_mm512_add_epi16(_mm512_mullo_epi16(_mm512_add_epi16(_mm512_mullo_epi16(sec,_mm512_set1_epi16(7)),_mm512_add_epi16(qd,three)),three),lv);
            __m512i c0=_mm512_cvtepu16_epi32(_mm512_castsi512_si256(cell)),c1=_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(cell,1));
            __m512i g0=_mm512_i32gather_epi32(c0,(const int*)GP,1),g1=_mm512_i32gather_epi32(c1,(const int*)GP,1);
            __m512i grp=_mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi32_epi16(_mm512_and_si512(g0,_mm512_set1_epi32(0xFF)))),_mm512_cvtepi32_epi16(_mm512_and_si512(g1,_mm512_set1_epi32(0xFF))),1);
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


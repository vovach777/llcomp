#pragma once
// pyr53 baseline v3:
// 1) Compact L1d in-place 5/3 tail (LLIP=1 default): packs LL into contiguous L1d buffer once w*h <= 16384 (<= 32 KiB/plane).
// 2) LL thumbnail coder (LLE25=1 default, LLE25C=1 default): 5/3(<=4) + integer Haar(->1x1) + 2B DC
//    + 25-symbol half-octave exponent alphabet e25 in 4-lane dynamic FSE4 (TL <= 8) + raw mantissas.
//    Zero static tables, zero MED, lossless for any W>=1, H>=1.

static int g_llip   = getenv("LLIP")   ? atoi(getenv("LLIP"))   : 1;
static int g_lle25  = getenv("LLE25")  ? atoi(getenv("LLE25"))  : 1;
static int g_lle25c = getenv("LLE25C") ? std::max(1, std::min(8, atoi(getenv("LLE25C")))) : 1;

static inline bool use_llip() { return g_llip != 0 || g_lle25 != 0; }

// First pyramid level l >= 1 whose LL plane fits in 32 KiB L1d (<= 16384 int16 samples).
static inline int find_l1_level(const Ctx& c) {
    if (c.L <= 1 || (size_t)c.lw[0] * c.lh[0] <= 16384u) return c.L;
    for (int l = 1; l < c.L; ++l)
        if ((size_t)c.lw[l] * c.lh[l] <= 16384u) return l;
    return c.L;
}

static inline void fwd_pyramid_ip(int16_t* P, int W, const Ctx& c, xf16::Work& wk) {
    const int lip = use_llip() ? find_l1_level(c) : c.L;
    for (int l = 0; l < lip; ++l) xf16::fwd2_ip(P, (size_t)W << l, c.lw[l], c.lh[l], wk);
    if (lip < c.L) {
        const int wp = c.lw[lip], hp = c.lh[lip];
        const size_t sw = size_t(wp) + ((wp & 63) == 0 ? 8u : 0u);
        thread_local std::vector<int16_t> l1;
        if (l1.size() < sw * size_t(hp)) l1.resize(sw * size_t(hp));
        for (int y = 0; y < hp; ++y)
            memcpy(l1.data() + size_t(y) * sw, P + (size_t(y) << lip) * size_t(W), size_t(wp) * 2);
        for (int l = lip; l < c.L; ++l)
            xf16::fwd2_ip(l1.data(), sw << (l - lip), c.lw[l], c.lh[l], wk);
        for (int y = 0; y < hp; ++y)
            memcpy(P + (size_t(y) << lip) * size_t(W), l1.data() + size_t(y) * sw, size_t(wp) * 2);
    }
}

static inline void inv_pyramid_ip(int16_t* P, int W, const Ctx& c, xf16::Work& wk) {
    const int lip = use_llip() ? find_l1_level(c) : c.L;
    if (lip < c.L) {
        const int wp = c.lw[lip], hp = c.lh[lip];
        const size_t sw = size_t(wp) + ((wp & 63) == 0 ? 8u : 0u);
        thread_local std::vector<int16_t> l1;
        if (l1.size() < sw * size_t(hp)) l1.resize(sw * size_t(hp));
        for (int y = 0; y < hp; ++y)
            memcpy(l1.data() + size_t(y) * sw, P + (size_t(y) << lip) * size_t(W), size_t(wp) * 2);
        for (int l = c.L - 1; l >= lip; --l)
            xf16::inv2_ip(l1.data(), sw << (l - lip), c.lw[l], c.lh[l], wk);
        for (int y = 0; y < hp; ++y)
            memcpy(P + (size_t(y) << lip) * size_t(W), l1.data() + size_t(y) * sw, size_t(wp) * 2);
    }
    for (int l = lip - 1; l >= 0; --l) xf16::inv2_ip(P, (size_t)W << l, c.lw[l], c.lh[l], wk);
}

// ---- e25 half-octave exponent alphabet (25 symbols, 0..4 exact, covers full uint16_t 0..65535) ----
namespace lle25 {
static constexpr int NE = 25;
static uint16_t e_base[NE];
static uint8_t  e_bits[NE];
static uint8_t  e_lut[2048];
static bool     e_ready = false;

static inline void init_e() {
    if (e_ready) return;
    for (int i = 0; i <= 4; ++i) { e_base[i] = uint16_t(i); e_bits[i] = 0; }
    uint32_t b = 5;
    for (int c = 5; c < NE; ++c) {
        int bits = (c == NE - 1) ? 16 : (c - 3) / 2;
        e_base[c] = uint16_t(b); e_bits[c] = uint8_t(bits); b += (1u << bits);
    }
    for (int v = 0; v < 2048; ++v) {
        int c = 0; while (c + 1 < NE && v >= e_base[c + 1]) ++c;
        e_lut[v] = uint8_t(c);
    }
    e_ready = true;
}

static inline int get_e(uint32_t z) {
    if (z < 2048u) return e_lut[z];
    int c = 17; while (c + 1 < NE && z >= e_base[c + 1]) ++c;
    return c;
}

struct BitW {
    uint8_t* p = nullptr;
    size_t len = 0;
    uint64_t acc = 0;
    int cnt = 0;
    inline void put(uint32_t val, int nbits) {
        if (!nbits) return;
        acc |= uint64_t(val) << cnt;
        cnt += nbits;
        while (cnt >= 8) { p[len++] = uint8_t(acc); acc >>= 8; cnt -= 8; }
    }
    inline void flush() {
        if (cnt > 0) { p[len++] = uint8_t(acc); acc = 0; cnt = 0; }
    }
};

struct BitR {
    const uint8_t* p = nullptr;
    const uint8_t* e = nullptr;
    uint64_t acc = 0;
    int cnt = 0;
    inline uint32_t get(int nbits) {
        if (!nbits) return 0;
        while (cnt < nbits) {
            uint8_t byte = (p < e) ? *p++ : 0;
            acc |= uint64_t(byte) << cnt;
            cnt += 8;
        }
        uint32_t v = uint32_t(acc & ((1u << nbits) - 1u));
        acc >>= nbits; cnt -= nbits;
        return v;
    }
};

struct HaarScratch {
    std::vector<int16_t> cur, next, tmpL, tmpH, col, clo, chi;
    struct Step { int w, h; size_t off; };
    std::vector<Step> steps;
};

static inline void haar_fwd_1d(const int16_t* in, int n, int16_t* lo, int16_t* hi) {
    const int nh = n >> 1;
    for (int i = 0; i < nh; ++i) {
        int a = in[2 * i], b = in[2 * i + 1], d = b - a;
        lo[i] = int16_t(a + (d >> 1)); hi[i] = int16_t(d);
    }
    if (n & 1) lo[nh] = in[n - 1];
}
static inline void haar_inv_1d(const int16_t* lo, const int16_t* hi, int n, int16_t* out) {
    const int nh = n >> 1;
    for (int i = 0; i < nh; ++i) {
        int d = hi[i], a = lo[i] - (d >> 1);
        out[2 * i] = int16_t(a); out[2 * i + 1] = int16_t(a + d);
    }
    if (n & 1) out[n - 1] = lo[nh];
}

static int16_t haar_2d_fwd(HaarScratch& hs, int w, int h, std::vector<uint16_t>& det) {
    det.clear();
    while (w > 1 || h > 1) {
        const int lw = (w + 1) >> 1, hw = w >> 1, lh = (h + 1) >> 1, hh = h >> 1;
        hs.tmpL.resize(size_t(h) * lw); hs.tmpH.resize(size_t(h) * hw);
        if (w > 1) {
            for (int y = 0; y < h; ++y)
                haar_fwd_1d(&hs.cur[size_t(y) * w], w, &hs.tmpL[size_t(y) * lw], &hs.tmpH[size_t(y) * hw]);
        } else memcpy(hs.tmpL.data(), hs.cur.data(), size_t(h) * lw * 2);
        hs.next.resize(size_t(lh) * lw);
        if (h > 1) {
            hs.col.resize(h); hs.clo.resize(lh); hs.chi.resize(hh);
            for (int x = 0; x < lw; ++x) {
                for (int y = 0; y < h; ++y) hs.col[y] = hs.tmpL[size_t(y) * lw + x];
                haar_fwd_1d(hs.col.data(), h, hs.clo.data(), hs.chi.data());
                for (int y = 0; y < lh; ++y) hs.next[size_t(y) * lw + x] = hs.clo[y];
                for (int y = 0; y < hh; ++y) det.push_back(zz16(hs.chi[y]));
            }
            for (int x = 0; x < hw; ++x) {
                for (int y = 0; y < h; ++y) hs.col[y] = hs.tmpH[size_t(y) * hw + x];
                haar_fwd_1d(hs.col.data(), h, hs.clo.data(), hs.chi.data());
                for (int y = 0; y < lh; ++y) det.push_back(zz16(hs.clo[y]));
                for (int y = 0; y < hh; ++y) det.push_back(zz16(hs.chi[y]));
            }
        } else {
            memcpy(hs.next.data(), hs.tmpL.data(), size_t(lh) * lw * 2);
            for (int x = 0; x < hw; ++x) det.push_back(zz16(hs.tmpH[x]));
        }
        hs.cur.swap(hs.next); w = lw; h = lh;
    }
    return hs.cur[0];
}

static void haar_2d_inv(HaarScratch& hs, int16_t dc, const int16_t* det, int W, int H) {
    hs.steps.clear();
    int w = W, h = H; size_t off = 0;
    while (w > 1 || h > 1) {
        const int lw = (w + 1) >> 1, hw = w >> 1, lh = (h + 1) >> 1, hh = h >> 1;
        hs.steps.push_back({w, h, off});
        off += (h > 1) ? (size_t(lw) * hh + size_t(hw) * (lh + hh)) : size_t(hw);
        w = lw; h = lh;
    }
    hs.cur.resize(1); hs.cur[0] = dc;
    for (int s = int(hs.steps.size()) - 1; s >= 0; --s) {
        w = hs.steps[s].w; h = hs.steps[s].h;
        const int lw = (w + 1) >> 1, hw = w >> 1, lh = (h + 1) >> 1, hh = h >> 1;
        size_t p = hs.steps[s].off;
        hs.tmpL.resize(size_t(h) * lw); hs.tmpH.resize(size_t(h) * hw);
        if (h > 1) {
            hs.col.resize(h); hs.clo.resize(lh); hs.chi.resize(hh);
            for (int x = 0; x < lw; ++x) {
                for (int y = 0; y < lh; ++y) hs.clo[y] = hs.cur[size_t(y) * lw + x];
                for (int y = 0; y < hh; ++y) hs.chi[y] = det[p++];
                haar_inv_1d(hs.clo.data(), hs.chi.data(), h, hs.col.data());
                for (int y = 0; y < h; ++y) hs.tmpL[size_t(y) * lw + x] = hs.col[y];
            }
            for (int x = 0; x < hw; ++x) {
                for (int y = 0; y < lh; ++y) hs.clo[y] = det[p++];
                for (int y = 0; y < hh; ++y) hs.chi[y] = det[p++];
                haar_inv_1d(hs.clo.data(), hs.chi.data(), h, hs.col.data());
                for (int y = 0; y < h; ++y) hs.tmpH[size_t(y) * hw + x] = hs.col[y];
            }
        } else {
            memcpy(hs.tmpL.data(), hs.cur.data(), size_t(h) * lw * 2);
            for (int x = 0; x < hw; ++x) hs.tmpH[x] = det[p++];
        }
        hs.next.resize(size_t(h) * w);
        if (w > 1) {
            for (int y = 0; y < h; ++y)
                haar_inv_1d(&hs.tmpL[size_t(y) * lw], &hs.tmpH[size_t(y) * hw], w, &hs.next[size_t(y) * w]);
        } else memcpy(hs.next.data(), hs.tmpL.data(), size_t(h) * w * 2);
        hs.cur.swap(hs.next);
    }
}

struct LBand { int l, ori, w, h, x0, r0, rs; };
static inline int16_t* lbrow(int16_t* buf, size_t sw, const LBand& b, int y) {
    return buf + size_t(b.r0 + y * b.rs) * sw + b.x0;
}
static inline const int16_t* lbrow(const int16_t* buf, size_t sw, const LBand& b, int y) {
    return buf + size_t(b.r0 + y * b.rs) * sw + b.x0;
}

static inline uint8_t q_act(int a, int nc) {
    if (nc == 4) return uint8_t(a < 3 ? 0 : (a < 10 ? 1 : (a < 32 ? 2 : 3)));
    if (nc == 6) return uint8_t(a < 2 ? 0 : (a < 5 ? 1 : (a < 12 ? 2 : (a < 28 ? 3 : (a < 64 ? 4 : 5)))));
    static const int t7[7] = {2, 4, 8, 15, 28, 54, 104};
    int c = 0; while (c < nc - 1 && c < 7 && a >= t7[c]) ++c;
    return uint8_t(c);
}

static void build_subbands(int bw, int bh, int& L4, int lw[8], int lh[8], int& cw, int& ch, std::vector<LBand>& bs) {
    L4 = 0; cw = bw; ch = bh;
    while (std::min(cw, ch) > 4 && L4 < 8) { lw[L4] = cw; lh[L4] = ch; cw = (cw + 1) >> 1; ch = (ch + 1) >> 1; ++L4; }
    bs.clear();
    bs.push_back({L4, 0, cw, ch, 0, 0, 1 << L4});
    for (int l = L4 - 1; l >= 0; --l) {
        const int w0 = (lw[l] + 1) >> 1, w1 = lw[l] >> 1, h0 = (lh[l] + 1) >> 1, h1 = lh[l] >> 1;
        const int s = 1 << l, s2 = s << 1;
        bs.push_back({l, 0, w1, h0, w0, 0, s2}); // HL
        bs.push_back({l, 1, w0, h1, 0,  s, s2}); // LH
        bs.push_back({l, 2, w1, h1, w0, s, s2}); // HH
    }
}

static inline void compute_row_cls(const int16_t* const llb[3], int pi, size_t sw,
                                   const std::vector<LBand>& bs, size_t grp, int ori, int y,
                                   int nc, uint8_t* kc) {
    const LBand& b = bs[grp + ori];
    if (nc == 1) { memset(kc, 0, size_t(b.w)); return; }
    const bool has_par = (grp >= 4);
    const int16_t* pr0 = nullptr, *pr1 = nullptr, *pr2 = nullptr;
    int pw0 = 0, pw1 = 0, pw2 = 0;
    if (has_par) {
        const LBand& p0 = bs[grp - 3], &p1 = bs[grp - 2], &p2 = bs[grp - 1];
        pr0 = lbrow(llb[pi], sw, p0, std::min(y >> 1, p0.h - 1)); pw0 = p0.w;
        pr1 = lbrow(llb[pi], sw, p1, std::min(y >> 1, p1.h - 1)); pw1 = p1.w;
        pr2 = lbrow(llb[pi], sw, p2, std::min(y >> 1, p2.h - 1)); pw2 = p2.w;
    }
    const int16_t* sr0 = nullptr, *sr1 = nullptr; int sw0 = 0, sw1 = 0;
    if (ori >= 1) { const LBand& s0 = bs[grp]; sr0 = lbrow(llb[pi], sw, s0, std::min(y, s0.h - 1)); sw0 = s0.w; }
    if (ori == 2) { const LBand& s1 = bs[grp + 1]; sr1 = lbrow(llb[pi], sw, s1, std::min(y, s1.h - 1)); sw1 = s1.w; }
    const int16_t* cr0 = (pi >= 1) ? lbrow(llb[0], sw, b, y) : nullptr;
    const int16_t* cr1 = (pi == 2) ? lbrow(llb[1], sw, b, y) : nullptr;

    for (int x = 0; x < b.w; ++x) {
        int par = 32;
        if (has_par) {
            int a0 = std::abs(int(pr0[std::min(x >> 1, pw0 - 1)]));
            int a1 = std::abs(int(pr1[std::min(x >> 1, pw1 - 1)]));
            int a2 = std::abs(int(pr2[std::min(x >> 1, pw2 - 1)]));
            par = (ori == 0 ? 2 * a0 + a1 + a2 : (ori == 1 ? 2 * a1 + a0 + a2 : 2 * a2 + a0 + a1)) >> 1;
        }
        int sib = 0;
        if (ori == 1) sib = std::abs(int(sr0[std::min(x, sw0 - 1)]));
        else if (ori == 2) sib = (std::abs(int(sr0[std::min(x, sw0 - 1)])) + std::abs(int(sr1[std::min(x, sw1 - 1)]))) >> 1;
        int cross = 0;
        if (cr0) cross += std::abs(int(cr0[x])) >> 1;
        if (cr1) cross += std::abs(int(cr1[x]));
        kc[x] = q_act(par + sib + cross, nc);
    }
}

static void enc_ctxsw_e25_stream(Out& o, const uint16_t* s, const uint8_t* c, size_t n, int nc, unsigned max_tl, std::vector<uint8_t>& tmp) {
    unsigned cnt[8 * 32] = {0}, nk[8] = {0}, mx[8] = {0};
    if (nc == 1) {
        for (size_t i = 0; i < n; ++i) cnt[s[i]]++;
        nk[0] = unsigned(n);
    } else {
        for (size_t i = 0; i < n; ++i) { cnt[c[i] * 32 + s[i]]++; nk[c[i]]++; }
    }
    unsigned present = 0, tl = 5;
    const unsigned tcap = std::min(max_tl, std::max(6u, bwv(uint32_t(n)) > 4 ? bwv(uint32_t(n)) - 4 : 6u));
    for (int k = 0; k < nc; ++k) {
        if (!nk[k]) continue;
        present |= 1u << k;
        unsigned* ck = &cnt[k * 32]; int dist = 0;
        for (unsigned v = 0; v < NE; ++v) if (ck[v]) { mx[k] = v; dist++; }
        if (dist == 1) { unsigned v = mx[k] ? 0 : 1; ck[v] = 1; nk[k]++; mx[k] = std::max(mx[k], v); }
        tl = std::max(tl, FSE_optimalTableLog(tcap, nk[k], mx[k]));
    }
    const size_t cap = n * 2 + 1024 + size_t(nc) * 64;
    if (tmp.size() < cap) tmp.resize(cap);
    uint8_t* dst = tmp.data(); size_t h = 0;
    dst[h++] = uint8_t(tl); dst[h++] = uint8_t(present); dst[h++] = uint8_t(present >> 8);
    constexpr size_t cts = FSE_CTABLE_SIZE_U32(9, 31);
    FSE_CTable ct[8 * cts];
    const void* stT[8]; const void* sTT[8];
    for (int k = 0; k < nc; ++k) {
        if (!(present >> k & 1)) continue;
        short norm[32];
        if (FSE_isError(FSE_normalizeCount(norm, tl, &cnt[k * 32], nk[k], mx[k]))) throw std::runtime_error("e25 norm");
        size_t hh = FSE_writeNCount(dst + h, cap - h, norm, mx[k], tl);
        if (FSE_isError(hh)) throw std::runtime_error("e25 ncount");
        h += hh;
        FSE_CTable* t = &ct[k * cts];
        if (FSE_isError(FSE_buildCTableU16(t, norm, mx[k], tl))) throw std::runtime_error("e25 ctable");
        FSE_CState_t tmpst; FSE_initCState(&tmpst, t); stT[k] = tmpst.stateTable; sTT[k] = tmpst.symbolTT;
    }
    BIT_CStream_t bc;
    if (FSE_isError(BIT_initCStream(&bc, dst + h, cap - h))) throw std::runtime_error("e25 bs");
    const size_t L = std::min<size_t>(n, 4); FSE_CState_t st[4]; size_t i = n;
    if (nc == 1) {
        for (size_t j = 0; j < L; ++j) { --i; FSE_initCState2(&st[i & 3], &ct[0], s[i]); }
        while (i > 0 && (i & 3)) { --i; FSE_encodeSymbol(&bc, &st[i & 3], s[i]); if ((i & 3) == 0) BIT_flushBits(&bc); }
        for (; i >= 4; i -= 4) {
            FSE_encodeSymbol(&bc, &st[(i - 1) & 3], s[i - 1]);
            FSE_encodeSymbol(&bc, &st[(i - 2) & 3], s[i - 2]);
            FSE_encodeSymbol(&bc, &st[(i - 3) & 3], s[i - 3]);
            FSE_encodeSymbol(&bc, &st[(i - 4) & 3], s[i - 4]);
            BIT_flushBits(&bc);
        }
    } else {
        for (size_t j = 0; j < L; ++j) { --i; FSE_initCState2(&st[i & 3], &ct[c[i] * cts], s[i]); }
        while (i > 0 && (i & 3)) {
            --i; FSE_CState_t& S_ = st[i & 3]; S_.stateTable = stT[c[i]]; S_.symbolTT = sTT[c[i]];
            FSE_encodeSymbol(&bc, &S_, s[i]); if ((i & 3) == 0) BIT_flushBits(&bc);
        }
        for (; i >= 4; i -= 4) {
            for (int j = 1; j <= 4; ++j) {
                size_t q = i - j; FSE_CState_t& S_ = st[q & 3]; S_.stateTable = stT[c[q]]; S_.symbolTT = sTT[c[q]];
                FSE_encodeSymbol(&bc, &S_, s[q]);
            }
            BIT_flushBits(&bc);
        }
    }
    for (size_t k = L; k-- > 0;) FSE_flushCState(&bc, &st[k]);
    size_t cs = BIT_closeCStream(&bc); if (!cs) throw std::runtime_error("e25 ovf");
    o.u8(8); o.var(h + cs); o.raw(dst, h + cs);
}

// Fast 4-lane decode for single-class (no kc indirection)
static inline void dec_e25_row_1cls(CtxDec& d, BitR& mr, int w, int16_t* r) {
    const size_t i0 = d.i;
    uint32_t L0 = d.st[i0 & 3], L1 = d.st[(i0 + 1) & 3], L2 = d.st[(i0 + 2) & 3], L3 = d.st[(i0 + 3) & 3];
    BIT_DStream_t bd = d.bd;
    const uint32_t* const T0 = d.T[0];
    int x = 0;
#define DECE1(Lk, idx) { \
    const uint32_t entry = T0[Lk]; \
    const uint32_t sym = entry >> 20; \
    Lk = (entry & 0xffffu) + uint32_t(BIT_readBits(&bd, (entry >> 16) & 15)); \
    r[idx] = unzz16(uint16_t(e_base[sym] + mr.get(e_bits[sym]))); \
}
    for (; x + 4 <= w; x += 4) { BIT_reloadDStream(&bd); DECE1(L0, x) DECE1(L1, x + 1) DECE1(L2, x + 2) DECE1(L3, x + 3) }
    const int t = w - x;
    if (t) { BIT_reloadDStream(&bd); DECE1(L0, x) if (t > 1) DECE1(L1, x + 1) if (t > 2) DECE1(L2, x + 2) }
#undef DECE1
    d.st[i0 & 3] = L0; d.st[(i0 + 1) & 3] = L1; d.st[(i0 + 2) & 3] = L2; d.st[(i0 + 3) & 3] = L3;
    d.bd = bd; d.i = i0 + size_t(w);
}

static inline void dec_e25_row_fse(CtxDec& d, BitR& mr, const uint8_t* kc, int w, int16_t* r) {
    const size_t i0 = d.i;
    uint32_t L0 = d.st[i0 & 3], L1 = d.st[(i0 + 1) & 3], L2 = d.st[(i0 + 2) & 3], L3 = d.st[(i0 + 3) & 3];
    BIT_DStream_t bd = d.bd;
    const uint32_t* const* T = d.T;
    int x = 0;
#define DECE(Lk, idx) { \
    const uint32_t entry = T[kc[idx]][Lk]; \
    const uint32_t sym = entry >> 20; \
    Lk = (entry & 0xffffu) + uint32_t(BIT_readBits(&bd, (entry >> 16) & 15)); \
    r[idx] = unzz16(uint16_t(e_base[sym] + mr.get(e_bits[sym]))); \
}
    for (; x + 4 <= w; x += 4) { BIT_reloadDStream(&bd); DECE(L0, x) DECE(L1, x + 1) DECE(L2, x + 2) DECE(L3, x + 3) }
    const int t = w - x;
    if (t) { BIT_reloadDStream(&bd); DECE(L0, x) if (t > 1) DECE(L1, x + 1) if (t > 2) DECE(L2, x + 2) }
#undef DECE
    d.st[i0 & 3] = L0; d.st[(i0 + 1) & 3] = L1; d.st[(i0 + 2) & 3] = L2; d.st[(i0 + 3) & 3] = L3;
    d.bd = bd; d.i = i0 + size_t(w);
}

struct LLState {
    std::vector<int16_t> buf[3];
    std::vector<int16_t> inv, hdet_i;
    std::vector<uint16_t> hdet_u, e25;
    std::vector<uint8_t> kc, mbytes;
    std::vector<LBand> bs;
    xf16::Work wk;
    HaarScratch hs;
    CtxDec dec;
};

static void enc_ll(Out& o, int16_t* const p[3], int pi, int W, const BandIP& b, std::vector<uint8_t>& tmp) {
    init_e();
    thread_local LLState st;
    const int bw = b.w, bh = b.h;
    const size_t sw = size_t(bw) + ((bw & 63) == 0 ? 8u : 0u);
    if (st.buf[pi].size() < sw * size_t(bh)) st.buf[pi].resize(sw * size_t(bh));
    for (int y = 0; y < bh; ++y)
        memcpy(st.buf[pi].data() + size_t(y) * sw, brow(p[pi], W, b, y), size_t(bw) * 2);

    if (bw == 1 && bh == 1) { o.raw(st.buf[pi].data(), 2); return; }

    int L4, lw[8], lh[8], cw, ch;
    build_subbands(bw, bh, L4, lw, lh, cw, ch, st.bs);
    for (int l = 0; l < L4; ++l)
        xf16::fwd2_ip(st.buf[pi].data(), sw << l, lw[l], lh[l], st.wk);

    st.hs.cur.resize(size_t(cw) * ch);
    for (int y = 0; y < ch; ++y)
        memcpy(&st.hs.cur[size_t(y) * cw], st.buf[pi].data() + (size_t(y) << L4) * sw, size_t(cw) * 2);
    int16_t dc = haar_2d_fwd(st.hs, cw, ch, st.hdet_u);
    o.raw(&dc, 2);

    const size_t n = size_t(bw) * bh - 1;
    st.e25.resize(n);
    const int nc = g_lle25c;
    if (nc > 1) st.kc.resize(n);
    if (st.mbytes.size() < n * 2 + 16) st.mbytes.resize(n * 2 + 16);
    BitW mw{st.mbytes.data(), 0, 0, 0};
    size_t pos = 0;
    for (uint16_t z : st.hdet_u) {
        int e = get_e(z);
        st.e25[pos] = uint16_t(e);
        if (nc > 1) st.kc[pos] = uint8_t(nc - 1);
        ++pos;
        mw.put(z - e_base[e], e_bits[e]);
    }
    const int16_t* llb[3] = { st.buf[0].data(), st.buf[1].data(), st.buf[2].data() };
    for (int l = L4 - 1; l >= 0; --l) {
        const size_t grp = 1 + size_t(L4 - 1 - l) * 3;
        for (int ori = 0; ori < 3; ++ori) {
            const LBand& sb = st.bs[grp + ori];
            for (int y = 0; y < sb.h; ++y) {
                if (nc > 1) compute_row_cls(llb, pi, sw, st.bs, grp, ori, y, nc, &st.kc[pos]);
                const int16_t* row = lbrow(llb[pi], sw, sb, y);
                for (int x = 0; x < sb.w; ++x) {
                    uint16_t z = zz16(row[x]);
                    int e = get_e(z);
                    st.e25[pos + x] = uint16_t(e);
                    mw.put(z - e_base[e], e_bits[e]);
                }
                pos += size_t(sb.w);
            }
        }
    }
    mw.flush();
    if (n < 16) {
        o.u8(0);
        for (size_t i = 0; i < n; ++i) o.u8(uint8_t(st.e25[i]));
    } else {
        enc_ctxsw_e25_stream(o, st.e25.data(), nc > 1 ? st.kc.data() : nullptr, n, nc, 8, tmp);
    }
    o.var(mw.len);
    if (mw.len) o.raw(st.mbytes.data(), mw.len);
}

static void dec_ll(In& in, int16_t* const p[3], int pi, int W, const BandIP& b) {
    init_e();
    thread_local LLState st;
    const int bw = b.w, bh = b.h;
    const size_t sw = size_t(bw) + ((bw & 63) == 0 ? 8u : 0u);
    if (st.buf[pi].size() < sw * size_t(bh)) st.buf[pi].resize(sw * size_t(bh));

    int16_t dc; memcpy(&dc, in.take(2), 2);
    if (bw == 1 && bh == 1) { brow(p[pi], W, b, 0)[0] = dc; st.buf[pi][0] = dc; return; }

    int L4, lw[8], lh[8], cw, ch;
    build_subbands(bw, bh, L4, lw, lh, cw, ch, st.bs);
    const size_t n = size_t(bw) * bh - 1;
    const int nc = g_lle25c;
    const uint8_t* raw_e = nullptr; size_t raw_pos = 0;
    if (n < 16) {
        if (in.u8() != 0) throw std::runtime_error("e25 raw");
        raw_e = in.take(n);
    } else {
        dec_ctxsw_init(in, st.dec, nc);
    }
    const size_t mlen = in.var();
    const uint8_t* mp = mlen ? in.take(mlen) : nullptr;
    BitR mr{mp, mp + mlen, 0, 0};

    const size_t nh = size_t(cw) * ch - 1;
    st.hdet_i.resize(nh);
    if (nh > 0) {
        if (raw_e) {
            for (size_t i = 0; i < nh; ++i) {
                uint8_t sym = raw_e[raw_pos++];
                st.hdet_i[i] = unzz16(uint16_t(e_base[sym] + mr.get(e_bits[sym])));
            }
        } else if (nc == 1) {
            dec_e25_row_1cls(st.dec, mr, int(nh), st.hdet_i.data());
        } else {
            st.kc.assign(nh, uint8_t(nc - 1));
            dec_e25_row_fse(st.dec, mr, st.kc.data(), int(nh), st.hdet_i.data());
        }
    }
    haar_2d_inv(st.hs, dc, st.hdet_i.data(), cw, ch);
    for (int y = 0; y < ch; ++y)
        memcpy(st.buf[pi].data() + (size_t(y) << L4) * sw, &st.hs.cur[size_t(y) * cw], size_t(cw) * 2);

    const int16_t* llb[3] = { st.buf[0].data(), st.buf[1].data(), st.buf[2].data() };
    if (nc > 1 && st.kc.size() < size_t(bw) + 32) st.kc.resize(size_t(bw) + 32);
    for (int l = L4 - 1; l >= 0; --l) {
        const size_t grp = 1 + size_t(L4 - 1 - l) * 3;
        for (int ori = 0; ori < 3; ++ori) {
            const LBand& sb = st.bs[grp + ori];
            for (int y = 0; y < sb.h; ++y) {
                int16_t* row = lbrow(st.buf[pi].data(), sw, sb, y);
                if (raw_e) {
                    for (int x = 0; x < sb.w; ++x) {
                        uint8_t sym = raw_e[raw_pos++];
                        row[x] = unzz16(uint16_t(e_base[sym] + mr.get(e_bits[sym])));
                    }
                } else if (nc == 1) {
                    dec_e25_row_1cls(st.dec, mr, sb.w, row);
                } else {
                    compute_row_cls(llb, pi, sw, st.bs, grp, ori, y, nc, st.kc.data());
                    dec_e25_row_fse(st.dec, mr, st.kc.data(), sb.w, row);
                }
            }
        }
    }

    int16_t* invp = st.buf[pi].data();
    if (nc > 1) {
        if (st.inv.size() < sw * size_t(bh)) st.inv.resize(sw * size_t(bh));
        memcpy(st.inv.data(), st.buf[pi].data(), sw * size_t(bh) * 2);
        invp = st.inv.data();
    }
    for (int l = L4 - 1; l >= 0; --l)
        xf16::inv2_ip(invp, sw << l, lw[l], lh[l], st.wk);
    for (int y = 0; y < bh; ++y)
        memcpy(brow(p[pi], W, b, y), invp + size_t(y) * sw, size_t(bw) * 2);
}
} // namespace lle25

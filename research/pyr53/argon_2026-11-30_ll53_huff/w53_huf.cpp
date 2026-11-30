// w53_huf.cpp - Task 3(b): Continue integer 5/3 wavelet to the end (<= 4) on the int16 LL 128 thumbnail
// and code all detail bands with static trained Huffman tables (trained strictly on train137):
//   Mode 1: W53-Direct  (64-sym direct zigzag 0..62 + esc 63, 32 parent+local contexts)
//   Mode 2: W53-RunTok  (R8F5-style (run_class, val_class) tokens + raw mantissas, 32 parent+local contexts - breaks 1-bit/sym floor!)
//   Mode 3: W53-QH      (palic-2r QH 4-pixel quad-letters + Rice tails + L raw bits on 5/3 detail bands!)
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>

static inline double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
static inline uint32_t bw(uint32_t v) { return v ? 32 - __builtin_clz(v) : 0; }
static inline uint16_t zz16(int16_t v) { return uint16_t((int32_t(v) << 1) ^ (int32_t(v) >> 15)); }
static inline int16_t unzz16(uint16_t z) { return int16_t((z >> 1) ^ -(z & 1)); }
static inline int16_t medf(int a, int b, int c) {
    int mn = a < b ? a : b, mx = a > b ? a : b;
    return int16_t(c >= mx ? mn : (c <= mn ? mx : a + b - c));
}

struct LLImg { std::string name; int w = 0, h = 0; std::vector<int16_t> p[3]; };
static LLImg load_ll(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb"); if (!f) { perror(path.c_str()); exit(1); }
    char mg[32]; LLImg im; im.name = path;
    if (!fgets(mg, sizeof mg, f) || fscanf(f, "%d %d", &im.w, &im.h) != 2) exit(1);
    fgetc(f); size_t n = size_t(im.w) * im.h;
    for (int c = 0; c < 3; ++c) { im.p[c].resize(n); if (fread(im.p[c].data(), 2, n, f) != n) exit(1); }
    fclose(f); return im;
}

// Exact reversible integer 5/3 1D lifting (same as pyr53.cpp / JPEG 2000)
static void lift53_fwd_1d(const int16_t* in, int n, int16_t* lo, int16_t* hi) {
    int nl = (n + 1) >> 1, nh = n >> 1;
    if (n == 1) { lo[0] = in[0]; return; }
    for (int i = 0; i < nl; ++i) lo[i] = in[2 * i];
    for (int i = 0; i < nh; ++i) hi[i] = in[2 * i + 1];
    // Predict: hi[i] -= (lo[i] + lo[min(i+1, nl-1)]) >> 1
    for (int i = 0; i < nh; ++i) {
        int r = (i + 1 < nl) ? lo[i + 1] : lo[nl - 1];
        hi[i] = int16_t(hi[i] - ((int(lo[i]) + r) >> 1));
    }
    // Update: lo[i] += (hi[max(i-1,0)] + hi[min(i, nh-1)] + 2) >> 2
    for (int i = 0; i < nl; ++i) {
        int l = (i > 0) ? hi[i - 1] : hi[0];
        int r = (i < nh) ? hi[i] : hi[nh - 1];
        lo[i] = int16_t(lo[i] + ((l + r + 2) >> 2));
    }
}
static void lift53_inv_1d(const int16_t* lo, const int16_t* hi, int n, int16_t* out) {
    int nl = (n + 1) >> 1, nh = n >> 1;
    if (n == 1) { out[0] = lo[0]; return; }
    std::vector<int16_t> L(nl), H(nh);
    for (int i = 0; i < nl; ++i) {
        int l = (i > 0) ? hi[i - 1] : hi[0];
        int r = (i < nh) ? hi[i] : hi[nh - 1];
        L[i] = int16_t(lo[i] - ((l + r + 2) >> 2));
    }
    for (int i = 0; i < nh; ++i) {
        int r = (i + 1 < nl) ? L[i + 1] : L[nl - 1];
        H[i] = int16_t(hi[i] + ((int(L[i]) + r) >> 1));
    }
    for (int i = 0; i < nl; ++i) out[2 * i] = L[i];
    for (int i = 0; i < nh; ++i) out[2 * i + 1] = H[i];
}

struct PyrBand {
    int w = 0, h = 0;
    std::vector<int16_t> d;
};
struct PyrDecomp {
    int L = 0;
    PyrBand ll;
    std::vector<PyrBand> hl, lh, hh; // index 0 = finest (level 0), L-1 = coarsest
};

static PyrDecomp fwd_53_all(const int16_t* src, int W, int H, int min_side = 4) {
    PyrDecomp P;
    int w = W, h = H;
    std::vector<int16_t> cur(src, src + size_t(W) * H);
    while (std::min(w, h) > min_side && P.L < 8) {
        int lw = (w + 1) >> 1, hw = w >> 1;
        int lh = (h + 1) >> 1, hh = h >> 1;
        // Horizontal pass
        std::vector<int16_t> tmpL(size_t(h) * lw), tmpH(size_t(h) * hw);
        for (int y = 0; y < h; ++y)
            lift53_fwd_1d(&cur[size_t(y) * w], w, &tmpL[size_t(y) * lw], &tmpH[size_t(y) * hw]);
        // Vertical pass on tmpL -> LL, LH; on tmpH -> HL, HH
        std::vector<int16_t> nextLL(size_t(lh) * lw);
        PyrBand bLH{lw, hh, std::vector<int16_t>(size_t(hh) * lw)};
        PyrBand bHL{hw, lh, std::vector<int16_t>(size_t(lh) * hw)};
        PyrBand bHH{hw, hh, std::vector<int16_t>(size_t(hh) * hw)};
        std::vector<int16_t> col(h), clo(lh), chi(hh);
        for (int x = 0; x < lw; ++x) {
            for (int y = 0; y < h; ++y) col[y] = tmpL[size_t(y) * lw + x];
            lift53_fwd_1d(col.data(), h, clo.data(), chi.data());
            for (int y = 0; y < lh; ++y) nextLL[size_t(y) * lw + x] = clo[y];
            for (int y = 0; y < hh; ++y) bLH.d[size_t(y) * lw + x] = chi[y];
        }
        for (int x = 0; x < hw; ++x) {
            for (int y = 0; y < h; ++y) col[y] = tmpH[size_t(y) * hw + x];
            lift53_fwd_1d(col.data(), h, clo.data(), chi.data());
            for (int y = 0; y < lh; ++y) bHL.d[size_t(y) * hw + x] = clo[y];
            for (int y = 0; y < hh; ++y) bHH.d[size_t(y) * hw + x] = chi[y];
        }
        P.hl.push_back(std::move(bHL));
        P.lh.push_back(std::move(bLH));
        P.hh.push_back(std::move(bHH));
        cur = std::move(nextLL);
        w = lw; h = lh; P.L++;
    }
    P.ll = {w, h, std::move(cur)};
    return P;
}

static void inv_53_all(const PyrDecomp& P, int W, int H, int16_t* dst) {
    int w = P.ll.w, h = P.ll.h;
    std::vector<int16_t> cur = P.ll.d;
    for (int l = P.L - 1; l >= 0; --l) {
        const auto& bHL = P.hl[l];
        const auto& bLH = P.lh[l];
        const auto& bHH = P.hh[l];
        int lw = w, hw = bHL.w, lh = h, hh = bLH.h;
        int nw = lw + hw, nh = lh + hh;
        std::vector<int16_t> tmpL(size_t(nh) * lw), tmpH(size_t(nh) * hw);
        std::vector<int16_t> clo(lh), chi(hh), col(nh);
        for (int x = 0; x < lw; ++x) {
            for (int y = 0; y < lh; ++y) clo[y] = cur[size_t(y) * lw + x];
            for (int y = 0; y < hh; ++y) chi[y] = bLH.d[size_t(y) * lw + x];
            lift53_inv_1d(clo.data(), chi.data(), nh, col.data());
            for (int y = 0; y < nh; ++y) tmpL[size_t(y) * lw + x] = col[y];
        }
        for (int x = 0; x < hw; ++x) {
            for (int y = 0; y < lh; ++y) clo[y] = bHL.d[size_t(y) * hw + x];
            for (int y = 0; y < hh; ++y) chi[y] = bHH.d[size_t(y) * hw + x];
            lift53_inv_1d(clo.data(), chi.data(), nh, col.data());
            for (int y = 0; y < nh; ++y) tmpH[size_t(y) * hw + x] = col[y];
        }
        cur.resize(size_t(nh) * nw);
        for (int y = 0; y < nh; ++y)
            lift53_inv_1d(&tmpL[size_t(y) * lw], &tmpH[size_t(y) * hw], nw, &cur[size_t(y) * nw]);
        w = nw; h = nh;
    }
    memcpy(dst, cur.data(), size_t(W) * H * 2);
}

struct BitW {
    std::vector<uint8_t> out; uint64_t buf = 0; int cnt = 0;
    inline void put(int n, uint64_t v) {
        if (!n) return;
        buf = (buf << n) | (v & ((n == 64) ? ~0ull : ((1ull << n) - 1)));
        cnt += n;
        while (cnt >= 8) { cnt -= 8; out.push_back(uint8_t(buf >> cnt)); }
    }
    void flush() { if (cnt > 0) { out.push_back(uint8_t(buf << (8 - cnt))); buf = 0; cnt = 0; } }
};
struct BitR {
    const uint8_t* p = nullptr; size_t len = 0; uint64_t pos = 0;
    void init(const uint8_t* ptr, size_t n) { p = ptr; len = n; pos = 0; }
    inline uint64_t peek64(uint64_t bp) const {
        size_t by = size_t(bp >> 3); uint64_t v = 0;
        if (__builtin_expect(by + 8 <= len, 1)) { memcpy(&v, p + by, 8); v = __builtin_bswap64(v); }
        else { for (size_t i = 0; i < 8 && by + i < len; ++i) v |= uint64_t(p[by + i]) << (56 - 8 * i); }
        return v << (bp & 7);
    }
    inline uint32_t get(int n) { if (!n) return 0; uint64_t w = peek64(pos); pos += uint64_t(n); return uint32_t(w >> (64 - n)); }
};

static void build_huff_lens(const uint64_t* freq, int N, int maxL, uint8_t* lens) {
    std::vector<std::pair<uint64_t, int>> syms;
    for (int i = 0; i < N; ++i) syms.push_back({std::max<uint64_t>(1, freq[i]), i});
    std::sort(syms.begin(), syms.end());
    struct Node { uint64_t w; std::vector<int> s; };
    std::vector<Node> prev;
    for (int L = 0; L < maxL; ++L) {
        std::vector<Node> cur; cur.reserve(N + prev.size() / 2);
        for (auto& kv : syms) cur.push_back({kv.first, {kv.second}});
        for (size_t i = 0; i + 1 < prev.size(); i += 2) {
            Node m; m.w = prev[i].w + prev[i + 1].w;
            m.s = prev[i].s; m.s.insert(m.s.end(), prev[i + 1].s.begin(), prev[i + 1].s.end());
            cur.push_back(std::move(m));
        }
        std::stable_sort(cur.begin(), cur.end(), [](const Node& a, const Node& b) { return a.w < b.w; });
        prev = std::move(cur);
    }
    memset(lens, 0, N);
    for (int i = 0; i < 2 * N - 2; ++i) for (int s : prev[i].s) lens[s]++;
}

template <int NS, int MAXL, int LB>
struct StaticHuff {
    uint8_t lens[NS];
    uint16_t code[NS];
    uint16_t lut[1 << LB];
    uint32_t max_code[MAXL + 1], first_code[MAXL + 1];
    uint16_t first_idx[MAXL + 1], syms_ord[NS];
    void build() {
        int ord[NS]; for (int i = 0; i < NS; ++i) ord[i] = i;
        std::stable_sort(ord, ord + NS, [&](int a, int b) { return lens[a] < lens[b]; });
        memset(lut, 0, sizeof lut); memset(max_code, 0, sizeof max_code);
        memset(first_code, 0, sizeof first_code); memset(first_idx, 0, sizeof first_idx);
        uint32_t cd = 0; int prev = lens[ord[0]], cur_l = 0;
        for (int i = 0; i < NS; ++i) {
            int s = ord[i], l = lens[s]; syms_ord[i] = uint16_t(s);
            cd <<= (l - prev); prev = l;
            if (l != cur_l) { for (int ll = cur_l + 1; ll <= l; ++ll) { first_idx[ll] = uint16_t(i); first_code[ll] = cd; } cur_l = l; }
            code[s] = uint16_t(cd); max_code[l] = cd + 1;
            if (l <= LB) { uint32_t lo = cd << (LB - l), n = 1u << (LB - l); for (uint32_t x = 0; x < n; ++x) lut[lo + x] = uint16_t(s | (l << 12)); }
            ++cd;
        }
    }
    inline void enc(BitW& bw, int sym) const { bw.put(lens[sym], code[sym]); }
    inline int dec(BitR& br) const {
        uint64_t w = br.peek64(br.pos);
        uint16_t e = lut[w >> (64 - LB)];
        if (__builtin_expect(e != 0, 1)) { br.pos += uint64_t(e >> 12); return int(e & 0xfff); }
        for (int l = LB + 1; l <= MAXL; ++l) {
            uint32_t v = uint32_t(w >> (64 - l));
            if (v < max_code[l]) { br.pos += uint64_t(l); return int(syms_ord[first_idx[l] + (v - first_code[l])]); }
        }
        fprintf(stderr, "StaticHuff dec fail\n"); exit(1);
    }
};

// Half-octave magnitude classes for z >= 0 (0:0, 1:1, 2:2, 3:3, 4:4, 5:5..6, 6:7..8, ...) -> 25 classes covering 0..65535
static constexpr int NVC = 25;
static uint16_t vc_base[NVC];
static uint8_t  vc_bits[NVC];
static uint8_t  vc_lut[1024];
static void init_vc() {
    vc_base[0]=0; vc_bits[0]=0;
    vc_base[1]=1; vc_bits[1]=0;
    vc_base[2]=2; vc_bits[2]=0;
    vc_base[3]=3; vc_bits[3]=0;
    vc_base[4]=4; vc_bits[4]=0;
    uint32_t b = 5;
    for (int c = 5; c < NVC; ++c) {
        int bits = (c - 3) / 2;
        if (c == NVC - 1) bits = 16;
        vc_base[c] = uint16_t(b); vc_bits[c] = uint8_t(bits);
        b += (1u << bits);
    }
    for (int v = 0; v < 1024; ++v) {
        int c = 0; while (c + 1 < NVC && v >= vc_base[c + 1]) ++c;
        vc_lut[v] = uint8_t(c);
    }
}
static inline int get_vc(uint32_t z) {
    if (z < 1024) return vc_lut[z];
    int c = 17; while (c + 1 < NVC && z >= vc_base[c + 1]) ++c;
    return c;
}

// Compute context 0..31 for detail coeff (y, x) in band ori (0=HL,1=LH,2=HH) at level l, plane pi (0=Y,1=U,2=V)
// Uses ONLY already-decoded info: parent level (l+1) all 3 orientations + same-band causal (up, left, up-left, up-right) + same-level already-decoded siblings + |Y| for U/V!
static inline int band_ctx(const PyrDecomp P[3], int pi, int l, int ori, int y, int x, const PyrBand& cur) {
    int act = 0;
    // Causal local neighbors in same band (strongest!)
    int n_loc = 0, sum_loc = 0;
    if (x > 0) { sum_loc += std::abs(int(cur.d[size_t(y) * cur.w + x - 1])) * 2; n_loc += 2; }
    if (y > 0) {
        sum_loc += std::abs(int(cur.d[size_t(y - 1) * cur.w + x])) * 2; n_loc += 2;
        if (x > 0) { sum_loc += std::abs(int(cur.d[size_t(y - 1) * cur.w + x - 1])); n_loc += 1; }
        if (x + 1 < cur.w) { sum_loc += std::abs(int(cur.d[size_t(y - 1) * cur.w + x + 1])); n_loc += 1; }
    }
    int loc = n_loc ? (sum_loc * 2 / n_loc) : 0; // ~2x avg local |v|

    // Parent activity (level l+1)
    int par = 0;
    if (l + 1 < P[pi].L) {
        const auto& pHL = P[pi].hl[l + 1];
        const auto& pLH = P[pi].lh[l + 1];
        const auto& pHH = P[pi].hh[l + 1];
        int py0 = std::min(y >> 1, pHL.h - 1), px0 = std::min(x >> 1, pHL.w - 1);
        int py1 = std::min(y >> 1, pLH.h - 1), px1 = std::min(x >> 1, pLH.w - 1);
        int py2 = std::min(y >> 1, pHH.h - 1), px2 = std::min(x >> 1, pHH.w - 1);
        int a0 = std::abs(int(pHL.d[size_t(py0) * pHL.w + px0]));
        int a1 = std::abs(int(pLH.d[size_t(py1) * pLH.w + px1]));
        int a2 = std::abs(int(pHH.d[size_t(py2) * pHH.w + px2]));
        if (ori == 0) par = (a0 * 2 + a1 + a2) >> 2;
        else if (ori == 1) par = (a1 * 2 + a0 + a2) >> 2;
        else par = (a2 * 2 + a0 + a1) >> 2;
    }

    // Same-level already decoded siblings (HL before LH before HH)
    int sib = 0;
    if (ori == 1) {
        const auto& bHL = P[pi].hl[l];
        sib = std::abs(int(bHL.d[size_t(std::min(y, bHL.h - 1)) * bHL.w + std::min(x, bHL.w - 1)]));
    } else if (ori == 2) {
        const auto& bHL = P[pi].hl[l];
        const auto& bLH = P[pi].lh[l];
        sib = (std::abs(int(bHL.d[size_t(std::min(y, bHL.h - 1)) * bHL.w + std::min(x, bHL.w - 1)]))
             + std::abs(int(bLH.d[size_t(std::min(y, bLH.h - 1)) * bLH.w + std::min(x, bLH.w - 1)]))) >> 1;
    }

    // Same-band |Y| for chroma U, V
    int yact = 0;
    if (pi > 0) {
        const auto& bY = (ori == 0) ? P[0].hl[l] : (ori == 1 ? P[0].lh[l] : P[0].hh[l]);
        yact = std::abs(int(bY.d[size_t(y) * bY.w + x])) >> 1;
    }

    act = loc + par + sib + yact;
    // Half-octave quantization into 16 bins (0..15)
    static const int th[15] = {1, 2, 4, 6, 9, 13, 19, 27, 38, 54, 76, 108, 152, 215, 305};
    int c = 0;
    while (c < 15 && act >= th[c]) ++c;
    // 32 contexts: Y (0..15) and UV (16..31)
    return (pi ? 16 : 0) + c;
}

// ---- Model A: W53-Tok (per-coeff half-octave token 0..24 + raw mantissa, 32 contexts + 1 LL root table)
struct W53TokModel {
    static constexpr int NCTX = 32;
    StaticHuff<NVC, 12, 10> H[NCTX];
    StaticHuff<NVC, 12, 10> Hll;
};

static W53TokModel train_w53_tok(const std::vector<LLImg>& imgs) {
    uint64_t cnt[32][NVC] = {{0}};
    uint64_t cnt_ll[NVC] = {0};
    for (auto& im : imgs) {
        PyrDecomp P[3];
        for (int pi = 0; pi < 3; ++pi) P[pi] = fwd_53_all(im.p[pi].data(), im.w, im.h, 4);
        for (int pi = 0; pi < 3; ++pi) {
            // Root LL via MED
            const auto& ll = P[pi].ll;
            for (int y = 0; y < ll.h; ++y) for (int x = 0; x < ll.w; ++x) {
                int pred = (y == 0 && x == 0) ? 0 : (y == 0 ? ll.d[x - 1] : (x == 0 ? ll.d[size_t(y - 1) * ll.w] : medf(ll.d[size_t(y) * ll.w + x - 1], ll.d[size_t(y - 1) * ll.w + x], ll.d[size_t(y - 1) * ll.w + x - 1])));
                cnt_ll[get_vc(zz16(int16_t(ll.d[size_t(y) * ll.w + x] - pred)))]++;
            }
            for (int l = P[pi].L - 1; l >= 0; --l) {
                const PyrBand* bs[3] = {&P[pi].hl[l], &P[pi].lh[l], &P[pi].hh[l]};
                for (int ori = 0; ori < 3; ++ori) {
                    const auto& b = *bs[ori];
                    for (int y = 0; y < b.h; ++y) for (int x = 0; x < b.w; ++x) {
                        int c = band_ctx(P, pi, l, ori, y, x, b);
                        cnt[c][get_vc(zz16(b.d[size_t(y) * b.w + x]))]++;
                    }
                }
            }
        }
    }
    W53TokModel M;
    build_huff_lens(cnt_ll, NVC, 12, M.Hll.lens); M.Hll.build();
    for (int c = 0; c < 32; ++c) { build_huff_lens(cnt[c], NVC, 12, M.H[c].lens); M.H[c].build(); }
    return M;
}

static std::vector<uint8_t> enc_w53_tok(const LLImg& im, const W53TokModel& M) {
    PyrDecomp P[3];
    for (int pi = 0; pi < 3; ++pi) P[pi] = fwd_53_all(im.p[pi].data(), im.w, im.h, 4);
    BitW bw_out; bw_out.out.reserve(size_t(im.w) * im.h * 3);
    for (int pi = 0; pi < 3; ++pi) {
        const auto& ll = P[pi].ll;
        for (int y = 0; y < ll.h; ++y) for (int x = 0; x < ll.w; ++x) {
            int pred = (y == 0 && x == 0) ? 0 : (y == 0 ? ll.d[x - 1] : (x == 0 ? ll.d[size_t(y - 1) * ll.w] : medf(ll.d[size_t(y) * ll.w + x - 1], ll.d[size_t(y - 1) * ll.w + x], ll.d[size_t(y - 1) * ll.w + x - 1])));
            uint16_t z = zz16(int16_t(ll.d[size_t(y) * ll.w + x] - pred));
            int vc = get_vc(z);
            M.Hll.enc(bw_out, vc);
            if (vc_bits[vc]) bw_out.put(vc_bits[vc], uint32_t(z) - vc_base[vc]);
        }
        for (int l = P[pi].L - 1; l >= 0; --l) {
            const PyrBand* bs[3] = {&P[pi].hl[l], &P[pi].lh[l], &P[pi].hh[l]};
            for (int ori = 0; ori < 3; ++ori) {
                const auto& b = *bs[ori];
                for (int y = 0; y < b.h; ++y) for (int x = 0; x < b.w; ++x) {
                    int c = band_ctx(P, pi, l, ori, y, x, b);
                    uint16_t z = zz16(b.d[size_t(y) * b.w + x]);
                    int vc = get_vc(z);
                    M.H[c].enc(bw_out, vc);
                    if (vc_bits[vc]) bw_out.put(vc_bits[vc], uint32_t(z) - vc_base[vc]);
                }
            }
        }
    }
    bw_out.flush();
    return bw_out.out;
}

static void dec_w53_tok(const uint8_t* data, size_t len, int W, int H, const W53TokModel& M, int16_t* out[3]) {
    BitR br; br.init(data, len);
    // Precompute pyramid geometry
    std::vector<int> ws, hs;
    int cw = W, ch = H;
    while (std::min(cw, ch) > 4 && int(ws.size()) < 8) {
        ws.push_back(cw); hs.push_back(ch);
        cw = (cw + 1) >> 1; ch = (ch + 1) >> 1;
    }
    int L = int(ws.size());
    PyrDecomp P[3];
    for (int pi = 0; pi < 3; ++pi) {
        P[pi].L = L;
        P[pi].ll = {cw, ch, std::vector<int16_t>(size_t(cw) * ch)};
        P[pi].hl.resize(L); P[pi].lh.resize(L); P[pi].hh.resize(L);
        for (int l = 0; l < L; ++l) {
            int lw = (ws[l] + 1) >> 1, hw = ws[l] >> 1, lh = (hs[l] + 1) >> 1, hh = hs[l] >> 1;
            P[pi].hl[l] = {hw, lh, std::vector<int16_t>(size_t(hw) * lh)};
            P[pi].lh[l] = {lw, hh, std::vector<int16_t>(size_t(lw) * hh)};
            P[pi].hh[l] = {hw, hh, std::vector<int16_t>(size_t(hw) * hh)};
        }
        auto& ll = P[pi].ll;
        for (int y = 0; y < ll.h; ++y) for (int x = 0; x < ll.w; ++x) {
            int vc = M.Hll.dec(br);
            uint32_t z = vc_base[vc] + (vc_bits[vc] ? br.get(vc_bits[vc]) : 0u);
            int pred = (y == 0 && x == 0) ? 0 : (y == 0 ? ll.d[x - 1] : (x == 0 ? ll.d[size_t(y - 1) * ll.w] : medf(ll.d[size_t(y) * ll.w + x - 1], ll.d[size_t(y - 1) * ll.w + x], ll.d[size_t(y - 1) * ll.w + x - 1])));
            ll.d[size_t(y) * ll.w + x] = int16_t(pred + unzz16(uint16_t(z)));
        }
        for (int l = L - 1; l >= 0; --l) {
            PyrBand* bs[3] = {&P[pi].hl[l], &P[pi].lh[l], &P[pi].hh[l]};
            for (int ori = 0; ori < 3; ++ori) {
                auto& b = *bs[ori];
                for (int y = 0; y < b.h; ++y) for (int x = 0; x < b.w; ++x) {
                    int c = band_ctx(P, pi, l, ori, y, x, b);
                    int vc = M.H[c].dec(br);
                    uint32_t z = vc_base[vc] + (vc_bits[vc] ? br.get(vc_bits[vc]) : 0u);
                    b.d[size_t(y) * b.w + x] = unzz16(uint16_t(z));
                }
            }
        }
        inv_53_all(P[pi], W, H, out[pi]);
    }
}

// ---- Model B: W53-QuadRun (Same 5/3 pyramid, but quiet bands/rows use 2-symbol or zero-run! Even better: test 2x2 quad-mask OR run-length token on quiet contexts!)
// Actually: let's test W53-Direct64 (0..62 + esc 63, exact sign/small-value probs) AND W53-RunTok (breaks 1-bit/sym zero floor!)
static constexpr int NR53 = 8;
static constexpr uint16_t r53_base[NR53] = {0, 1, 2, 3, 4, 6, 10, 18};
static constexpr uint8_t  r53_bits[NR53] = {0, 0, 0, 0, 1, 2,  3,  8};
static inline int r53_cls(uint32_t r) {
    if (r < 4) return int(r);
    if (r < 6) return 4;
    if (r < 10) return 5;
    if (r < 18) return 6;
    return 7;
}
// For W53-RunTok: non-zero val_cls is 0..23 (vc - 1), sym = rc * 24 + (vc - 1), plus EOB = 8 * 24 = 192 -> 193 symbols!
struct W53RunModel {
    static constexpr int NCTX = 32;
    static constexpr int NS = NR53 * 24 + 1;
    static constexpr int EOB = NR53 * 24;
    StaticHuff<NS, 15, 9> H[NCTX];
    StaticHuff<NVC, 12, 10> Hll;
};

static W53RunModel train_w53_run(const std::vector<LLImg>& imgs) {
    static uint64_t cnt[32][W53RunModel::NS];
    uint64_t cnt_ll[NVC] = {0};
    memset(cnt, 0, sizeof cnt);
    for (auto& im : imgs) {
        PyrDecomp P[3];
        for (int pi = 0; pi < 3; ++pi) P[pi] = fwd_53_all(im.p[pi].data(), im.w, im.h, 4);
        for (int pi = 0; pi < 3; ++pi) {
            const auto& ll = P[pi].ll;
            for (int y = 0; y < ll.h; ++y) for (int x = 0; x < ll.w; ++x) {
                int pred = (y == 0 && x == 0) ? 0 : (y == 0 ? ll.d[x - 1] : (x == 0 ? ll.d[size_t(y - 1) * ll.w] : medf(ll.d[size_t(y) * ll.w + x - 1], ll.d[size_t(y - 1) * ll.w + x], ll.d[size_t(y - 1) * ll.w + x - 1])));
                cnt_ll[get_vc(zz16(int16_t(ll.d[size_t(y) * ll.w + x] - pred)))]++;
            }
            for (int l = P[pi].L - 1; l >= 0; --l) {
                const PyrBand* bs[3] = {&P[pi].hl[l], &P[pi].lh[l], &P[pi].hh[l]};
                for (int ori = 0; ori < 3; ++ori) {
                    const auto& b = *bs[ori];
                    for (int y = 0; y < b.h; ++y) {
                        int x = 0;
                        while (x < b.w) {
                            int c = band_ctx(P, pi, l, ori, y, x, b); // context at start of run!
                            int run = 0;
                            while (x < b.w && b.d[size_t(y) * b.w + x] == 0) { ++run; ++x; }
                            if (x == b.w) { cnt[c][W53RunModel::EOB]++; break; }
                            int rc = r53_cls(uint32_t(run));
                            int vc = get_vc(zz16(b.d[size_t(y) * b.w + x])) - 1;
                            cnt[c][rc * 24 + vc]++;
                            ++x;
                        }
                    }
                }
            }
        }
    }
    W53RunModel M;
    build_huff_lens(cnt_ll, NVC, 12, M.Hll.lens); M.Hll.build();
    for (int c = 0; c < 32; ++c) { build_huff_lens(cnt[c], W53RunModel::NS, 15, M.H[c].lens); M.H[c].build(); }
    return M;
}

static std::vector<uint8_t> enc_w53_run(const LLImg& im, const W53RunModel& M) {
    PyrDecomp P[3];
    for (int pi = 0; pi < 3; ++pi) P[pi] = fwd_53_all(im.p[pi].data(), im.w, im.h, 4);
    BitW bw_out; bw_out.out.reserve(size_t(im.w) * im.h * 3);
    for (int pi = 0; pi < 3; ++pi) {
        const auto& ll = P[pi].ll;
        for (int y = 0; y < ll.h; ++y) for (int x = 0; x < ll.w; ++x) {
            int pred = (y == 0 && x == 0) ? 0 : (y == 0 ? ll.d[x - 1] : (x == 0 ? ll.d[size_t(y - 1) * ll.w] : medf(ll.d[size_t(y) * ll.w + x - 1], ll.d[size_t(y - 1) * ll.w + x], ll.d[size_t(y - 1) * ll.w + x - 1])));
            uint16_t z = zz16(int16_t(ll.d[size_t(y) * ll.w + x] - pred));
            int vc = get_vc(z);
            M.Hll.enc(bw_out, vc);
            if (vc_bits[vc]) bw_out.put(vc_bits[vc], uint32_t(z) - vc_base[vc]);
        }
        for (int l = P[pi].L - 1; l >= 0; --l) {
            const PyrBand* bs[3] = {&P[pi].hl[l], &P[pi].lh[l], &P[pi].hh[l]};
            for (int ori = 0; ori < 3; ++ori) {
                const auto& b = *bs[ori];
                for (int y = 0; y < b.h; ++y) {
                    int x = 0;
                    while (x < b.w) {
                        int c = band_ctx(P, pi, l, ori, y, x, b);
                        int run = 0;
                        while (x < b.w && b.d[size_t(y) * b.w + x] == 0) { ++run; ++x; }
                        if (x == b.w) { M.H[c].enc(bw_out, W53RunModel::EOB); break; }
                        int rc = r53_cls(uint32_t(run));
                        uint16_t z = zz16(b.d[size_t(y) * b.w + x]);
                        int vc = get_vc(z);
                        M.H[c].enc(bw_out, rc * 24 + (vc - 1));
                        if (r53_bits[rc]) bw_out.put(r53_bits[rc], uint32_t(run) - r53_base[rc]);
                        if (vc_bits[vc]) bw_out.put(vc_bits[vc], uint32_t(z) - vc_base[vc]);
                        ++x;
                    }
                }
            }
        }
    }
    bw_out.flush();
    return bw_out.out;
}

static void dec_w53_run(const uint8_t* data, size_t len, int W, int H, const W53RunModel& M, int16_t* out[3]) {
    BitR br; br.init(data, len);
    std::vector<int> ws, hs;
    int cw = W, ch = H;
    while (std::min(cw, ch) > 4 && int(ws.size()) < 8) { ws.push_back(cw); hs.push_back(ch); cw = (cw + 1) >> 1; ch = (ch + 1) >> 1; }
    int L = int(ws.size());
    PyrDecomp P[3];
    for (int pi = 0; pi < 3; ++pi) {
        P[pi].L = L;
        P[pi].ll = {cw, ch, std::vector<int16_t>(size_t(cw) * ch)};
        P[pi].hl.resize(L); P[pi].lh.resize(L); P[pi].hh.resize(L);
        for (int l = 0; l < L; ++l) {
            int lw = (ws[l] + 1) >> 1, hw = ws[l] >> 1, lh = (hs[l] + 1) >> 1, hh = hs[l] >> 1;
            P[pi].hl[l] = {hw, lh, std::vector<int16_t>(size_t(hw) * lh, 0)};
            P[pi].lh[l] = {lw, hh, std::vector<int16_t>(size_t(lw) * hh, 0)};
            P[pi].hh[l] = {hw, hh, std::vector<int16_t>(size_t(hw) * hh, 0)};
        }
        auto& ll = P[pi].ll;
        for (int y = 0; y < ll.h; ++y) for (int x = 0; x < ll.w; ++x) {
            int vc = M.Hll.dec(br);
            uint32_t z = vc_base[vc] + (vc_bits[vc] ? br.get(vc_bits[vc]) : 0u);
            int pred = (y == 0 && x == 0) ? 0 : (y == 0 ? ll.d[x - 1] : (x == 0 ? ll.d[size_t(y - 1) * ll.w] : medf(ll.d[size_t(y) * ll.w + x - 1], ll.d[size_t(y - 1) * ll.w + x], ll.d[size_t(y - 1) * ll.w + x - 1])));
            ll.d[size_t(y) * ll.w + x] = int16_t(pred + unzz16(uint16_t(z)));
        }
        for (int l = L - 1; l >= 0; --l) {
            PyrBand* bs[3] = {&P[pi].hl[l], &P[pi].lh[l], &P[pi].hh[l]};
            for (int ori = 0; ori < 3; ++ori) {
                auto& b = *bs[ori];
                for (int y = 0; y < b.h; ++y) {
                    int x = 0;
                    while (x < b.w) {
                        int c = band_ctx(P, pi, l, ori, y, x, b);
                        int sym = M.H[c].dec(br);
                        if (sym == W53RunModel::EOB) break;
                        int rc = sym / 24, vc = (sym % 24) + 1;
                        uint32_t run = r53_base[rc] + (r53_bits[rc] ? br.get(r53_bits[rc]) : 0u);
                        uint32_t z = vc_base[vc] + (vc_bits[vc] ? br.get(vc_bits[vc]) : 0u);
                        x += int(run);
                        b.d[size_t(y) * b.w + x] = unzz16(uint16_t(z));
                        ++x;
                    }
                }
            }
        }
        inv_53_all(P[pi], W, H, out[pi]);
    }
}

static std::vector<LLImg> load_list(const std::string& dir, const std::string& listfile) {
    std::vector<LLImg> res;
    FILE* f = fopen(listfile.c_str(), "r"); char line[256];
    while (fgets(line, sizeof line, f)) {
        std::string s(line); while (!s.empty() && (s.back()=='\n'||s.back()=='\r')) s.pop_back();
        if (!s.empty()) res.push_back(load_ll(dir + "/" + s));
    }
    fclose(f); return res;
}

int main() {
    init_vc();
    auto trn = load_list("train147_ll", "split_train137.txt");
    auto dev = load_list("train147_ll", "split_dev10.txt");
    std::vector<std::string> v41_names;
    { FILE* f = fopen("/working_dir/c_da16cfbddb51a79d/downloads/valid_SHA256SUMS", "r"); char h[128], fn[256]; while (fscanf(f, "%127s %255s", h, fn) == 2) v41_names.push_back(fn); fclose(f); }
    std::vector<LLImg> v41; for (auto& fn : v41_names) v41.push_back(load_ll("valid41_ll/" + fn));
    std::vector<std::string> our12 = {
        "alexander-shustov-73.ll", "andrew-ruiz-376.ll", "clem-onojeghuo-33741.ll", "dogancan-ozturan-395.ll",
        "felix-russell-saw-140699.ll", "jason-briscoe-149782.ll", "juskteez-vu-1041.ll", "kazuend-28556.ll",
        "martin-wessely-211.ll", "veeterzy-82537.ll", "vita-vilcina-3055.ll", "wojciech-szaturski-3611.ll"
    };

    auto Mtok = train_w53_tok(trn);
    auto Mrun = train_w53_run(trn);

    auto run_eval = [&](const char* name, auto enc_fn, auto dec_fn) {
        for (int is_v = 0; is_v < 2; ++is_v) {
            const auto& set = is_v ? v41 : dev;
            size_t tot_b = 0, b12 = 0, tot_px = 0;
            std::vector<std::vector<uint8_t>> cbufs;
            for (auto& im : set) {
                auto c = enc_fn(im);
                size_t n = size_t(im.w) * im.h;
                std::vector<int16_t> o0(n), o1(n), o2(n);
                int16_t* op[3] = {o0.data(), o1.data(), o2.data()};
                dec_fn(c.data(), c.size(), im.w, im.h, op);
                if (o0 != im.p[0] || o1 != im.p[1] || o2 != im.p[2]) { fprintf(stderr, "MISMATCH %s %s\n", name, im.name.c_str()); exit(1); }
                tot_b += c.size(); tot_px += n;
                std::string bn = im.name.substr(im.name.find_last_of('/') + 1);
                if (std::find(our12.begin(), our12.end(), bn) != our12.end()) b12 += c.size();
                if (is_v && (bn == "jason-briscoe-149782.ll" || bn == "kazuend-28556.ll" || bn == "vita-vilcina-3055.ll"))
                    printf("    %s: %zu B\n", bn.c_str(), c.size());
                cbufs.push_back(std::move(c));
            }
            double t0 = now_s();
            for (int r = 0; r < 20; ++r) {
                for (size_t i = 0; i < set.size(); ++i) {
                    size_t n = size_t(set[i].w) * set[i].h;
                    std::vector<int16_t> o0(n), o1(n), o2(n);
                    int16_t* op[3] = {o0.data(), o1.data(), o2.data()};
                    dec_fn(cbufs[i].data(), cbufs[i].size(), set[i].w, set[i].h, op);
                }
            }
            double dm = (double(tot_px) * 20.0 / 1e6) / (now_s() - t0);
            if (is_v)
                printf("  %-20s | valid41: %7zu B (vs L128 %+.2f%%) | our12: %6zu B (vs L128 %+.2f%%) | dec %.1f MP/s | ok=1\n",
                       name, tot_b, (double(tot_b)-920049.0)/920049.0*100.0, b12, (double(b12)-244850.0)/244850.0*100.0, dm);
            else
                printf("  %-20s | dev10  : %7zu B (vs L128 %+.2f%%) | dec %.1f MP/s | ok=1\n",
                       name, tot_b, (double(tot_b)-187995.0)/187995.0*100.0, dm);
        }
    };
    run_eval("W53-Tok (32 ctx)", [&](const LLImg& im){ return enc_w53_tok(im, Mtok); }, [&](const uint8_t* d, size_t l, int w, int h, int16_t* op[3]){ dec_w53_tok(d, l, w, h, Mtok, op); });
    run_eval("W53-RunTok (32 ctx)", [&](const LLImg& im){ return enc_w53_run(im, Mrun); }, [&](const uint8_t* d, size_t l, int w, int h, int16_t* op[3]){ dec_w53_run(d, l, w, h, Mrun, op); });
    return 0;
}

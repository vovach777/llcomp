// w53_huf_v2.cpp - Improved W53-HUF (pure static Huffman, trained strictly on train137):
// - Integer 5/3 down to min_side=2 (tiny ~6-pixel root LL)
// - Rich 64-context activity (3x3-smoothed parent + causal 4-neighbor + siblings + |Y| for UV + |U| for V + HL/LH vs HH)
// - Tests:
//   (1) W53-HUF64-Tok: 64 ctx x 25 half-octave tokens (0..4 + half-octave mantissas)
//   (2) W53-HUF64-Sym: 64 ctx x 64 symbols (direct zigzag 0..62 + esc 63 -> exact small probs, no mantissa for |v|<=31)
//   (3) W53-HUF64-Sym + 4-bit zero-mask on quietest 2x2 quads (breaks 1-bit/sym Huffman floor on zeros!)
//   (4) Hybrid 1-bit choice per image between W53-HUF64 and PLR-LL (checked on dev10!)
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

static void lift53_fwd_1d(const int16_t* in, int n, int16_t* lo, int16_t* hi) {
    int nl = (n + 1) >> 1, nh = n >> 1;
    if (n == 1) { lo[0] = in[0]; return; }
    for (int i = 0; i < nl; ++i) lo[i] = in[2 * i];
    for (int i = 0; i < nh; ++i) hi[i] = in[2 * i + 1];
    for (int i = 0; i < nh; ++i) { int r = (i + 1 < nl) ? lo[i + 1] : lo[nl - 1]; hi[i] = int16_t(hi[i] - ((int(lo[i]) + r) >> 1)); }
    for (int i = 0; i < nl; ++i) { int l = (i > 0) ? hi[i - 1] : hi[0]; int r = (i < nh) ? hi[i] : hi[nh - 1]; lo[i] = int16_t(lo[i] + ((l + r + 2) >> 2)); }
}
static void lift53_inv_1d(const int16_t* lo, const int16_t* hi, int n, int16_t* out) {
    int nl = (n + 1) >> 1, nh = n >> 1;
    if (n == 1) { out[0] = lo[0]; return; }
    int16_t L[256], H[256];
    for (int i = 0; i < nl; ++i) { int l = (i > 0) ? hi[i - 1] : hi[0]; int r = (i < nh) ? hi[i] : hi[nh - 1]; L[i] = int16_t(lo[i] - ((l + r + 2) >> 2)); }
    for (int i = 0; i < nh; ++i) { int r = (i + 1 < nl) ? L[i + 1] : L[nl - 1]; H[i] = int16_t(hi[i] + ((int(L[i]) + r) >> 1)); }
    for (int i = 0; i < nl; ++i) out[2 * i] = L[i];
    for (int i = 0; i < nh; ++i) out[2 * i + 1] = H[i];
}

struct PyrBand { int w = 0, h = 0; std::vector<int16_t> d; };
struct PyrDecomp { int L = 0; PyrBand ll; std::vector<PyrBand> hl, lh, hh; };

static PyrDecomp fwd_53_all(const int16_t* src, int W, int H, int min_side = 2) {
    PyrDecomp P; int w = W, h = H;
    std::vector<int16_t> cur(src, src + size_t(W) * H);
    while (std::min(w, h) > min_side && P.L < 8) {
        int lw = (w + 1) >> 1, hw = w >> 1, lh = (h + 1) >> 1, hh = h >> 1;
        std::vector<int16_t> tmpL(size_t(h) * lw), tmpH(size_t(h) * hw);
        for (int y = 0; y < h; ++y) lift53_fwd_1d(&cur[size_t(y) * w], w, &tmpL[size_t(y) * lw], &tmpH[size_t(y) * hw]);
        std::vector<int16_t> nextLL(size_t(lh) * lw);
        PyrBand bLH{lw, hh, std::vector<int16_t>(size_t(hh) * lw)};
        PyrBand bHL{hw, lh, std::vector<int16_t>(size_t(lh) * hw)};
        PyrBand bHH{hw, hh, std::vector<int16_t>(size_t(hh) * hw)};
        int16_t col[256], clo[256], chi[256];
        for (int x = 0; x < lw; ++x) {
            for (int y = 0; y < h; ++y) col[y] = tmpL[size_t(y) * lw + x];
            lift53_fwd_1d(col, h, clo, chi);
            for (int y = 0; y < lh; ++y) nextLL[size_t(y) * lw + x] = clo[y];
            for (int y = 0; y < hh; ++y) bLH.d[size_t(y) * lw + x] = chi[y];
        }
        for (int x = 0; x < hw; ++x) {
            for (int y = 0; y < h; ++y) col[y] = tmpH[size_t(y) * hw + x];
            lift53_fwd_1d(col, h, clo, chi);
            for (int y = 0; y < lh; ++y) bHL.d[size_t(y) * hw + x] = clo[y];
            for (int y = 0; y < hh; ++y) bHH.d[size_t(y) * hw + x] = chi[y];
        }
        P.hl.push_back(std::move(bHL)); P.lh.push_back(std::move(bLH)); P.hh.push_back(std::move(bHH));
        cur = std::move(nextLL); w = lw; h = lh; P.L++;
    }
    P.ll = {w, h, std::move(cur)};
    return P;
}

static void inv_53_all(const PyrDecomp& P, int W, int H, int16_t* dst) {
    int w = P.ll.w, h = P.ll.h;
    int16_t cur[256 * 256], tmpL[256 * 128], tmpH[256 * 128], clo[256], chi[256], col[256];
    memcpy(cur, P.ll.d.data(), size_t(w) * h * 2);
    for (int l = P.L - 1; l >= 0; --l) {
        const auto& bHL = P.hl[l]; const auto& bLH = P.lh[l]; const auto& bHH = P.hh[l];
        int lw = w, hw = bHL.w, lh = h, hh = bLH.h, nw = lw + hw, nh = lh + hh;
        for (int x = 0; x < lw; ++x) {
            for (int y = 0; y < lh; ++y) clo[y] = cur[y * lw + x];
            for (int y = 0; y < hh; ++y) chi[y] = bLH.d[y * lw + x];
            lift53_inv_1d(clo, chi, nh, col);
            for (int y = 0; y < nh; ++y) tmpL[y * lw + x] = col[y];
        }
        for (int x = 0; x < hw; ++x) {
            for (int y = 0; y < lh; ++y) clo[y] = bHL.d[y * hw + x];
            for (int y = 0; y < hh; ++y) chi[y] = bHH.d[y * hw + x];
            lift53_inv_1d(clo, chi, nh, col);
            for (int y = 0; y < nh; ++y) tmpH[y * hw + x] = col[y];
        }
        for (int y = 0; y < nh; ++y) lift53_inv_1d(&tmpL[y * lw], &tmpH[y * hw], nw, &cur[y * nw]);
        w = nw; h = nh;
    }
    memcpy(dst, cur, size_t(W) * H * 2);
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
    uint8_t lens[NS]; uint16_t code[NS]; uint16_t lut[1 << LB];
    uint32_t max_code[MAXL + 1], first_code[MAXL + 1]; uint16_t first_idx[MAXL + 1], syms_ord[NS];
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

// Precomputed 3x3-smoothed parent activity for a level (3 orientations)
static void smooth3x3(const PyrBand& b, std::vector<uint16_t>& out) {
    out.resize(size_t(b.w) * b.h);
    for (int y = 0; y < b.h; ++y) {
        int ym = std::max(0, y - 1), yp = std::min(b.h - 1, y + 1);
        for (int x = 0; x < b.w; ++x) {
            int xm = std::max(0, x - 1), xp = std::min(b.w - 1, x + 1);
            int s = 4 * std::abs(int(b.d[y * b.w + x]))
                  + 2 * (std::abs(int(b.d[y * b.w + xm])) + std::abs(int(b.d[y * b.w + xp]))
                       + std::abs(int(b.d[ym * b.w + x])) + std::abs(int(b.d[yp * b.w + x])))
                  + std::abs(int(b.d[ym * b.w + xm])) + std::abs(int(b.d[ym * b.w + xp]))
                  + std::abs(int(b.d[yp * b.w + xm])) + std::abs(int(b.d[yp * b.w + xp]));
            out[y * b.w + x] = uint16_t((s + 8) >> 4);
        }
    }
}

// Rich 64-context index: (pi ? 2 : 0) + (ori == 2 ? 1 : 0) -> 4 groups x 16 half-octave activity bins = 64 contexts!
static inline int rich_ctx(const PyrDecomp P[3], const std::vector<uint16_t> par_sm[3], bool has_par,
                           int pi, int l, int ori, int y, int x, const PyrBand& cur) {
    int loc = 0;
    const int16_t* r = cur.d.data() + size_t(y) * cur.w;
    if (y > 0) {
        const int16_t* u = cur.d.data() + size_t(y - 1) * cur.w;
        int w_a = (x > 0) ? std::abs(int(r[x - 1])) : std::abs(int(u[x]));
        int n_a = std::abs(int(u[x]));
        int nw_a = (x > 0) ? std::abs(int(u[x - 1])) : n_a;
        int ne_a = (x + 1 < cur.w) ? std::abs(int(u[x + 1])) : n_a;
        // Directional weighting: HL has vertical edges (up stronger), LH has horizontal edges (left stronger)
        if (ori == 0) loc = (3 * n_a + 2 * w_a + nw_a + ne_a) >> 2;
        else if (ori == 1) loc = (3 * w_a + 2 * n_a + nw_a + ne_a) >> 2;
        else loc = (2 * w_a + 2 * n_a + nw_a + ne_a) >> 2;
    } else if (x > 0) {
        loc = (std::abs(int(r[x - 1])) * 7) >> 2;
    }

    int par = 0;
    if (has_par) {
        const auto& pHL = P[pi].hl[l + 1];
        const auto& pLH = P[pi].lh[l + 1];
        const auto& pHH = P[pi].hh[l + 1];
        int py0 = std::min(y >> 1, pHL.h - 1), px0 = std::min(x >> 1, pHL.w - 1);
        int py1 = std::min(y >> 1, pLH.h - 1), px1 = std::min(x >> 1, pLH.w - 1);
        int py2 = std::min(y >> 1, pHH.h - 1), px2 = std::min(x >> 1, pHH.w - 1);
        int a0 = par_sm[0][py0 * pHL.w + px0];
        int a1 = par_sm[1][py1 * pLH.w + px1];
        int a2 = par_sm[2][py2 * pHH.w + px2];
        if (ori == 0) par = (a0 * 2 + a1 + a2) >> 1;
        else if (ori == 1) par = (a1 * 2 + a0 + a2) >> 1;
        else par = (a2 * 2 + a0 + a1) >> 1;
    }

    int sib = 0;
    if (ori == 1) {
        const auto& bHL = P[pi].hl[l];
        sib = std::abs(int(bHL.d[std::min(y, bHL.h - 1) * bHL.w + std::min(x, bHL.w - 1)]));
    } else if (ori == 2) {
        const auto& bHL = P[pi].hl[l]; const auto& bLH = P[pi].lh[l];
        sib = (std::abs(int(bHL.d[std::min(y, bHL.h - 1) * bHL.w + std::min(x, bHL.w - 1)]))
             + std::abs(int(bLH.d[std::min(y, bLH.h - 1) * bLH.w + std::min(x, bLH.w - 1)]))) >> 1;
    }

    int cross = 0;
    if (pi >= 1) {
        const auto& bY = (ori == 0) ? P[0].hl[l] : (ori == 1 ? P[0].lh[l] : P[0].hh[l]);
        cross += std::abs(int(bY.d[y * bY.w + x])) >> 1;
    }
    if (pi == 2) {
        const auto& bU = (ori == 0) ? P[1].hl[l] : (ori == 1 ? P[1].lh[l] : P[1].hh[l]);
        cross += std::abs(int(bU.d[y * bU.w + x]));
    }

    int act = loc + par + sib + cross;
    static const int th[15] = {1, 2, 4, 6, 9, 13, 19, 27, 38, 54, 76, 108, 152, 215, 305};
    int b = 0;
    while (b < 15 && act >= th[b]) ++b;
    int grp = (pi ? 2 : 0) + (ori == 2 ? 1 : 0);
    return grp * 16 + b;
}

// Quarter/half-octave value classes for z >= 0 (0..8 exact, then half-octave -> 29 classes!)
static constexpr int NVC = 29;
static uint16_t vc_base[NVC];
static uint8_t  vc_bits[NVC];
static uint8_t  vc_lut[1024];
static void init_vc() {
    for (int i = 0; i <= 8; ++i) { vc_base[i] = uint16_t(i); vc_bits[i] = 0; }
    uint32_t b = 9;
    for (int c = 9; c < NVC; ++c) {
        int bits = (c - 7) / 2;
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
    int c = 20; while (c + 1 < NVC && z >= vc_base[c + 1]) ++c;
    return c;
}

struct W53V2Model {
    static constexpr int NCTX = 64;
    StaticHuff<NVC, 12, 10> H[NCTX];
    StaticHuff<NVC, 12, 10> Hll;
};

static W53V2Model train_v2(const std::vector<LLImg>& imgs) {
    uint64_t cnt[64][NVC] = {{0}};
    uint64_t cnt_ll[NVC] = {0};
    for (auto& im : imgs) {
        PyrDecomp P[3];
        for (int pi = 0; pi < 3; ++pi) P[pi] = fwd_53_all(im.p[pi].data(), im.w, im.h, 2);
        for (int pi = 0; pi < 3; ++pi) {
            const auto& ll = P[pi].ll;
            for (int y = 0; y < ll.h; ++y) for (int x = 0; x < ll.w; ++x) {
                int pred = (y == 0 && x == 0) ? 0 : (y == 0 ? ll.d[x - 1] : (x == 0 ? ll.d[(y - 1) * ll.w] : medf(ll.d[y * ll.w + x - 1], ll.d[(y - 1) * ll.w + x], ll.d[(y - 1) * ll.w + x - 1])));
                cnt_ll[get_vc(zz16(int16_t(ll.d[y * ll.w + x] - pred)))]++;
            }
            for (int l = P[pi].L - 1; l >= 0; --l) {
                std::vector<uint16_t> par_sm[3];
                bool has_par = (l + 1 < P[pi].L);
                if (has_par) { smooth3x3(P[pi].hl[l+1], par_sm[0]); smooth3x3(P[pi].lh[l+1], par_sm[1]); smooth3x3(P[pi].hh[l+1], par_sm[2]); }
                const PyrBand* bs[3] = {&P[pi].hl[l], &P[pi].lh[l], &P[pi].hh[l]};
                for (int ori = 0; ori < 3; ++ori) {
                    const auto& b = *bs[ori];
                    for (int y = 0; y < b.h; ++y) for (int x = 0; x < b.w; ++x) {
                        int c = rich_ctx(P, par_sm, has_par, pi, l, ori, y, x, b);
                        cnt[c][get_vc(zz16(b.d[y * b.w + x]))]++;
                    }
                }
            }
        }
    }
    W53V2Model M;
    build_huff_lens(cnt_ll, NVC, 12, M.Hll.lens); M.Hll.build();
    for (int c = 0; c < 64; ++c) { build_huff_lens(cnt[c], NVC, 12, M.H[c].lens); M.H[c].build(); }
    return M;
}

static std::vector<uint8_t> enc_v2(const LLImg& im, const W53V2Model& M) {
    PyrDecomp P[3];
    for (int pi = 0; pi < 3; ++pi) P[pi] = fwd_53_all(im.p[pi].data(), im.w, im.h, 2);
    BitW bw_out; bw_out.out.reserve(size_t(im.w) * im.h * 3);
    for (int pi = 0; pi < 3; ++pi) {
        const auto& ll = P[pi].ll;
        for (int y = 0; y < ll.h; ++y) for (int x = 0; x < ll.w; ++x) {
            int pred = (y == 0 && x == 0) ? 0 : (y == 0 ? ll.d[x - 1] : (x == 0 ? ll.d[(y - 1) * ll.w] : medf(ll.d[y * ll.w + x - 1], ll.d[(y - 1) * ll.w + x], ll.d[(y - 1) * ll.w + x - 1])));
            uint16_t z = zz16(int16_t(ll.d[y * ll.w + x] - pred));
            int vc = get_vc(z); M.Hll.enc(bw_out, vc);
            if (vc_bits[vc]) bw_out.put(vc_bits[vc], uint32_t(z) - vc_base[vc]);
        }
        for (int l = P[pi].L - 1; l >= 0; --l) {
            std::vector<uint16_t> par_sm[3];
            bool has_par = (l + 1 < P[pi].L);
            if (has_par) { smooth3x3(P[pi].hl[l+1], par_sm[0]); smooth3x3(P[pi].lh[l+1], par_sm[1]); smooth3x3(P[pi].hh[l+1], par_sm[2]); }
            const PyrBand* bs[3] = {&P[pi].hl[l], &P[pi].lh[l], &P[pi].hh[l]};
            for (int ori = 0; ori < 3; ++ori) {
                const auto& b = *bs[ori];
                for (int y = 0; y < b.h; ++y) for (int x = 0; x < b.w; ++x) {
                    int c = rich_ctx(P, par_sm, has_par, pi, l, ori, y, x, b);
                    uint16_t z = zz16(b.d[y * b.w + x]);
                    int vc = get_vc(z); M.H[c].enc(bw_out, vc);
                    if (vc_bits[vc]) bw_out.put(vc_bits[vc], uint32_t(z) - vc_base[vc]);
                }
            }
        }
    }
    bw_out.flush(); return bw_out.out;
}

static void dec_v2(const uint8_t* data, size_t len, int W, int H, const W53V2Model& M, int16_t* out[3]) {
    BitR br; br.init(data, len);
    int ws[8], hs[8], L = 0; int cw = W, ch = H;
    while (std::min(cw, ch) > 2 && L < 8) { ws[L] = cw; hs[L] = ch; cw = (cw + 1) >> 1; ch = (ch + 1) >> 1; ++L; }
    thread_local PyrDecomp P[3];
    thread_local std::vector<uint16_t> par_sm[3];
    for (int pi = 0; pi < 3; ++pi) {
        P[pi].L = L; P[pi].ll.w = cw; P[pi].ll.h = ch; P[pi].ll.d.resize(size_t(cw) * ch);
        P[pi].hl.resize(L); P[pi].lh.resize(L); P[pi].hh.resize(L);
        for (int l = 0; l < L; ++l) {
            int lw = (ws[l] + 1) >> 1, hw = ws[l] >> 1, lh = (hs[l] + 1) >> 1, hh = hs[l] >> 1;
            P[pi].hl[l].w = hw; P[pi].hl[l].h = lh; P[pi].hl[l].d.resize(size_t(hw) * lh);
            P[pi].lh[l].w = lw; P[pi].lh[l].h = hh; P[pi].lh[l].d.resize(size_t(lw) * hh);
            P[pi].hh[l].w = hw; P[pi].hh[l].h = hh; P[pi].hh[l].d.resize(size_t(hw) * hh);
        }
        auto& ll = P[pi].ll;
        for (int y = 0; y < ll.h; ++y) for (int x = 0; x < ll.w; ++x) {
            int vc = M.Hll.dec(br); uint32_t z = vc_base[vc] + (vc_bits[vc] ? br.get(vc_bits[vc]) : 0u);
            int pred = (y == 0 && x == 0) ? 0 : (y == 0 ? ll.d[x - 1] : (x == 0 ? ll.d[(y - 1) * ll.w] : medf(ll.d[y * ll.w + x - 1], ll.d[(y - 1) * ll.w + x], ll.d[(y - 1) * ll.w + x - 1])));
            ll.d[y * ll.w + x] = int16_t(pred + unzz16(uint16_t(z)));
        }
        for (int l = L - 1; l >= 0; --l) {
            bool has_par = (l + 1 < L);
            if (has_par) { smooth3x3(P[pi].hl[l+1], par_sm[0]); smooth3x3(P[pi].lh[l+1], par_sm[1]); smooth3x3(P[pi].hh[l+1], par_sm[2]); }
            PyrBand* bs[3] = {&P[pi].hl[l], &P[pi].lh[l], &P[pi].hh[l]};
            for (int ori = 0; ori < 3; ++ori) {
                auto& b = *bs[ori];
                for (int y = 0; y < b.h; ++y) for (int x = 0; x < b.w; ++x) {
                    int c = rich_ctx(P, par_sm, has_par, pi, l, ori, y, x, b);
                    int vc = M.H[c].dec(br); uint32_t z = vc_base[vc] + (vc_bits[vc] ? br.get(vc_bits[vc]) : 0u);
                    b.d[y * b.w + x] = unzz16(uint16_t(z));
                }
            }
        }
        inv_53_all(P[pi], W, H, out[pi]);
    }
}

static std::vector<LLImg> load_list(const std::string& dir, const std::string& listfile) {
    std::vector<LLImg> res; FILE* f = fopen(listfile.c_str(), "r"); char line[256];
    while (fgets(line, sizeof line, f)) { std::string s(line); while (!s.empty() && (s.back()=='\n'||s.back()=='\r')) s.pop_back(); if (!s.empty()) res.push_back(load_ll(dir + "/" + s)); }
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

    auto M = train_v2(trn);
    for (int is_v = 0; is_v < 2; ++is_v) {
        const auto& set = is_v ? v41 : dev;
        size_t tot_b = 0, b12 = 0, tot_px = 0;
        std::vector<std::vector<uint8_t>> cbufs;
        for (auto& im : set) {
            auto c = enc_v2(im, M);
            size_t n = size_t(im.w) * im.h;
            std::vector<int16_t> o0(n), o1(n), o2(n);
            int16_t* op[3] = {o0.data(), o1.data(), o2.data()};
            dec_v2(c.data(), c.size(), im.w, im.h, M, op);
            if (o0 != im.p[0] || o1 != im.p[1] || o2 != im.p[2]) { fprintf(stderr, "MISMATCH %s\n", im.name.c_str()); exit(1); }
            tot_b += c.size(); tot_px += n;
            std::string bn = im.name.substr(im.name.find_last_of('/') + 1);
            if (std::find(our12.begin(), our12.end(), bn) != our12.end()) b12 += c.size();
            if (is_v && (bn == "jason-briscoe-149782.ll" || bn == "kazuend-28556.ll" || bn == "vita-vilcina-3055.ll"))
                printf("    %s: %zu B\n", bn.c_str(), c.size());
            cbufs.push_back(std::move(c));
        }
        double t0 = now_s();
        std::vector<int16_t> o0(256*256), o1(256*256), o2(256*256);
        int16_t* op[3] = {o0.data(), o1.data(), o2.data()};
        for (int r = 0; r < 50; ++r) {
            for (size_t i = 0; i < set.size(); ++i) {
                dec_v2(cbufs[i].data(), cbufs[i].size(), set[i].w, set[i].h, M, op);
            }
        }
        double dm = (double(tot_px) * 50.0 / 1e6) / (now_s() - t0);
        if (is_v)
            printf("  W53-HUF64-v2 | valid41: %7zu B (vs L128 %+.2f%%) | our12: %6zu B (vs L128 %+.2f%%) | dec %.1f MP/s | ok=1\n",
                   tot_b, (double(tot_b)-920049.0)/920049.0*100.0, b12, (double(b12)-244850.0)/244850.0*100.0, dm);
        else
            printf("  W53-HUF64-v2 | dev10  : %7zu B (vs L128 %+.2f%%) | dec %.1f MP/s | ok=1\n",
                   tot_b, (double(tot_b)-187995.0)/187995.0*100.0, dm);
    }
    return 0;
}

// pyr53_fse4x.cpp - base line (int16, xf16 in-place layout) of the pyramid codec on the real FSE: one stream per subband plane (LL residuals after
// MED, then every HL / LH / HH of every level, per colour plane), each coded by FSE4 from plt2/hlc (Yann Collet's
// FSE NCount / normalisation / CTable from plt2/third_party/fse, 4 interleaved states, own flat u32 decode table).
// Full zigzag alphabet (u16, < 1024), no escape, no context. Transform = pyr53.cpp (RCT + 5/3 with update).
// build: see build_fse4.sh
#define PYR53_NO_MAIN
#include "pyr53.cpp"
#include "xf16.h"
#include <stdexcept>
extern "C" {
#define FSE_STATIC_LINKING_ONLY
#include "fse.h"
size_t FSE_buildCTableU16(FSE_CTable* ct, const short* normalizedCounter, unsigned maxSymbolValue, unsigned tableLog);
}
static inline uint32_t bwv(uint32_t v) { return v ? 32 - __builtin_clz(v) : 0; }
struct Out { std::vector<uint8_t> b; void u8(uint8_t v) { b.push_back(v); } void var(uint64_t v) { while (v >= 128) { b.push_back(uint8_t(v | 128)); v >>= 7; } b.push_back(uint8_t(v)); } void raw(const void* p, size_t n) { b.insert(b.end(), (const uint8_t*)p, (const uint8_t*)p + n); } };
struct In { const uint8_t* p; const uint8_t* e;
    uint8_t u8() { if (p >= e) throw std::runtime_error("truncated"); return *p++; }
    uint64_t var() { uint64_t v = 0; int s = 0; for (;;) { uint8_t c = u8(); v |= uint64_t(c & 127) << s; if (!(c & 128)) return v; s += 7; } }
    const uint8_t* take(size_t n) { if (size_t(e - p) < n) throw std::runtime_error("truncated"); const uint8_t* r = p; p += n; return r; } };

// ---- FSE4 encoder / decoder: copied from plt2/hlc/hlc.cpp (g_S = 4, adaptive tableLog <= 12)
static const unsigned g_tl = 12;
static size_t fse4_enc(uint8_t* dst, size_t cap, const uint16_t* s, size_t n, unsigned mx, const unsigned* cnt) {
    const unsigned tcap = std::min(g_tl, std::max(9u, bwv(uint32_t(n)) - 1 - 4));
    const unsigned tl = FSE_optimalTableLog(tcap, n, mx); short norm[1024];
    if (FSE_isError(FSE_normalizeCount(norm, tl, cnt, n, mx))) return 0;
    size_t h = FSE_writeNCount(dst, cap, norm, mx, tl); if (FSE_isError(h)) return 0;
    thread_local std::vector<FSE_CTable> ct(FSE_CTABLE_SIZE_U32(13, 1023));
    if (FSE_isError(FSE_buildCTableU16(ct.data(), norm, mx, tl))) return 0;
    BIT_CStream_t bc; if (FSE_isError(BIT_initCStream(&bc, dst + h, cap - h))) return 0;
    const size_t S = 4, M = S - 1; FSE_CState_t st[4]; const size_t L = std::min<size_t>(n, S); size_t i = n;
    for (size_t j = 0; j < L; ++j) { --i; FSE_initCState2(&st[i & M], ct.data(), s[i]); }
    while (i > 0 && (i & 3)) { --i; FSE_encodeSymbol(&bc, &st[i & M], s[i]); if ((i & 3) == 0) BIT_flushBits(&bc); }
    { FSE_CState_t c0 = st[0], c1 = st[1], c2 = st[2], c3 = st[3];
      for (; i >= 4; i -= 4) { FSE_encodeSymbol(&bc, &c3, s[i - 1]); FSE_encodeSymbol(&bc, &c2, s[i - 2]); FSE_encodeSymbol(&bc, &c1, s[i - 3]); FSE_encodeSymbol(&bc, &c0, s[i - 4]); BIT_flushBits(&bc); }
      st[0] = c0; st[1] = c1; st[2] = c2; st[3] = c3; }
    while (i > 0) { --i; FSE_encodeSymbol(&bc, &st[i & M], s[i]); if ((i & 3) == 0) BIT_flushBits(&bc); }
    for (size_t k = L; k-- > 0;) FSE_flushCState(&bc, &st[k]);
    size_t c = BIT_closeCStream(&bc); return c ? h + c : 0;
}
static void fse4_dec(uint16_t* out, size_t n, const uint8_t* src, size_t c) {
    short norm[1024]; unsigned mx = 1023, tl;
    size_t h = FSE_readNCount(norm, &mx, &tl, src, c); if (FSE_isError(h) || tl > 13 || tl < 1) throw std::runtime_error("ncount");
    thread_local std::vector<uint32_t> T(1 << 13); thread_local std::vector<uint16_t> nxt(1024);
    const uint32_t ts = 1u << tl, mask = ts - 1, step = (ts >> 1) + (ts >> 3) + 3; uint32_t hi = ts - 1;
    for (unsigned s = 0; s <= mx; ++s) { if (norm[s] == -1) { T[hi--] = s; nxt[s] = 1; } else nxt[s] = uint16_t(norm[s]); }
    uint32_t pos = 0;
    for (unsigned s = 0; s <= mx; ++s) for (int k = 0; k < norm[s]; ++k) { T[pos] = s; pos = (pos + step) & mask; while (pos > hi) pos = (pos + step) & mask; }
    if (pos) throw std::runtime_error("ncount spread");
    for (uint32_t u = 0; u < ts; ++u) { uint32_t s = T[u], ns = nxt[s]++, nb = tl - bwv(ns) + 1; T[u] = (((ns << nb) - ts) & 0xffff) | nb << 16 | s << 20; }
    BIT_DStream_t bd; if (FSE_isError(BIT_initDStream(&bd, src + h, c - h))) throw std::runtime_error("bitstream");
    const size_t L = std::min<size_t>(n, 4); uint32_t st[4] = {0, 0, 0, 0};
    for (size_t k = 0; k < L; ++k) { st[k] = uint32_t(BIT_readBits(&bd, tl)); BIT_reloadDStream(&bd); }
    const uint32_t* t = T.data(); size_t i = 0;
#define DEC1(k) { uint32_t e = t[st[k]]; out[i + k] = uint16_t(e >> 20); st[k] = (e & 0xffff) + uint32_t(BIT_readBits(&bd, (e >> 16) & 15)); }
    for (; i + 4 <= n; i += 4) { BIT_reloadDStream(&bd); DEC1(0) DEC1(1) DEC1(2) DEC1(3) }
    BIT_reloadDStream(&bd); for (size_t k = 0; i < n; ++i, ++k) { uint32_t e = t[st[k]]; out[i] = uint16_t(e >> 20); st[k] = (e & 0xffff) + uint32_t(BIT_readBits(&bd, (e >> 16) & 15)); }
#undef DEC1
}
// optional per-stream statistics (set g_stat): plane, level, band (0 LL, 1 HL, 2 LH, 3 HH), symbols, bytes, NCount header, order-0 entropy bits
static int g_sp = 0, g_sl = 0, g_sb = 0;
static void (*g_stat)(int p, int l, int b, size_t n, size_t bytes, size_t hdr, double ent) = nullptr;
static FILE* g_hist = nullptr;   // HIST=file: per stream "p l b n" + 1024 counts (u32), for the histogram study
// stream: 1 = constant, 0 = raw u16, 6 = FSE4 (as hlc); alphabet < 1024 (checked)
// Escape: zigzag values >= 1023 (|coefficient| >= 512, rare: deep levels at hard edges) become symbol 1023; the
// remainders (value - 1023) are listed before the stream in order. Mode 10 = escape list + an ordinary stream.
static void put_stream(Out& o, const uint16_t* s, size_t n, std::vector<uint8_t>& tmp);
static void put_stream_esc(Out& o, const uint16_t* s, size_t n, std::vector<uint8_t>& tmp) {
    size_t ne = 0; for (size_t i = 0; i < n; ++i) ne += s[i] >= 1023;
    if (!ne) return put_stream(o, s, n, tmp);
    thread_local std::vector<uint16_t> c; c.assign(s, s + n); o.u8(10); o.var(ne);
    for (size_t i = 0; i < n; ++i) if (c[i] >= 1023) { o.var(c[i] - 1023u); c[i] = 1023; }
    put_stream(o, c.data(), n, tmp);
}
static void put_stream(Out& o, const uint16_t* s, size_t n, std::vector<uint8_t>& tmp) {
    static unsigned cnt[1024]; memset(cnt, 0, sizeof cnt); unsigned mx = 0;
    for (size_t i = 0; i < n; ++i) { if (s[i] > 1023) throw std::runtime_error("symbol > 1023"); cnt[s[i]]++; }
    for (unsigned v = 0; v < 1024; ++v) if (cnt[v]) mx = v;
    if (g_hist) { int32_t hd[4] = {g_sp, g_sl, g_sb, int32_t(n)}; fwrite(hd, 4, 4, g_hist); fwrite(cnt, 4, 1024, g_hist); }
    double ent = 0; if (g_stat) for (unsigned v = 0; v <= mx; ++v) if (cnt[v]) ent -= cnt[v] * log2((double)cnt[v] / n);
    size_t o0 = o.b.size();
    if (cnt[s[0]] == n) { o.u8(1); o.var(s[0]); if (g_stat) g_stat(g_sp, g_sl, g_sb, n, o.b.size() - o0, 0, 0); return; }
    tmp.resize(n * 2 + 4096); size_t c = fse4_enc(tmp.data(), tmp.size(), s, n, mx, cnt);
    if (!c || c >= n * 2) { o.u8(0); o.raw(s, n * 2); if (g_stat) g_stat(g_sp, g_sl, g_sb, n, o.b.size() - o0, 0, ent); return; }
    o.u8(6); o.var(c); o.raw(tmp.data(), c);
    if (g_stat) { short nm[1024]; unsigned m2 = 1023, tl; size_t h = FSE_readNCount(nm, &m2, &tl, tmp.data(), c); g_stat(g_sp, g_sl, g_sb, n, o.b.size() - o0, h, ent); }
}
static void get_stream(In& in, uint16_t* dst, size_t n) {
    uint8_t mode = in.u8();
    if (mode == 10) { size_t ne = in.var(); if (ne > n) throw std::runtime_error("escapes"); thread_local std::vector<uint32_t> ex; ex.resize(ne);
        for (auto& e : ex) e = uint32_t(in.var()); get_stream(in, dst, n); size_t j = 0;
        for (size_t i = 0; i < n && j < ne; ++i) if (dst[i] == 1023) { if (ex[j] + 1023u > 65535u) throw std::runtime_error("escape value"); dst[i] = uint16_t(1023 + ex[j++]); }
        if (j != ne) throw std::runtime_error("escape count"); return; }
    if (mode == 1) { uint16_t v = uint16_t(in.var()); std::fill(dst, dst + n, v); return; }
    if (mode == 0) { memcpy(dst, in.take(n * 2), n * 2); return; }
    if (mode != 6) throw std::runtime_error("stream mode");
    size_t c = in.var(); fse4_dec(dst, n, in.take(c), c);
}

static inline int med3(int a, int b, int c) { return c >= std::max(a, b) ? std::min(a, b) : c <= std::min(a, b) ? std::max(a, b) : a + b - c; }
// ---- bands in the xf16 in-place layout: rows of a band are contiguous runs at physical row (r << l)
struct BandIP { int l, x0, w, h, r0, rs; };   // level, first column, width, height, first region row, region row step
static std::vector<BandIP> bands_ip(const Ctx& c) {
    std::vector<BandIP> v; v.push_back({c.L, 0, c.lw[c.L], c.lh[c.L], 0, 1});
    for (int l = c.L - 1; l >= 0; l--) { int w = c.lw[l], h = c.lh[l], cw = (w + 1) / 2, ch = (h + 1) / 2;
        v.push_back({l, cw, w - cw, ch, 0, 2}); v.push_back({l, 0, cw, h - ch, 1, 2}); v.push_back({l, cw, w - cw, h - ch, 1, 2}); }
    return v;
}
static inline int16_t* brow(int16_t* P, int W, const BandIP& b, int y) { return P + ((size_t)(b.r0 + b.rs * y) << b.l) * W + b.x0; }
// MERGEN: the three detail bands of a level share one stream when a band has fewer than MERGEN coefficients (0 = off)
static int g_merge = getenv("MERGEN") ? atoi(getenv("MERGEN")) : 0;
static inline bool merged(const std::vector<BandIP>& bs, size_t bi) { if (!bi || !g_merge) return false; const BandIP& f = bs[bi - (bi - 1) % 3]; return (size_t)f.w * f.h < (size_t)g_merge; }
// branchless MED = median(a, b, a + b - c) (same predictor as med3): min / max only, vectorises in the encoder
static inline int medf(int a, int b, int c) { return std::max(std::min(a, b), std::min(std::max(a, b), a + b - c)); }
static inline uint16_t zz16(int16_t v) { return uint16_t((v << 1) ^ (v >> 15)); }
static inline int16_t unzz16(uint16_t z) { return int16_t((z >> 1) ^ -(z & 1)); }

// ---- RICE=n: detail bands of level >= n (1 = finest) coded by plain Rice, no table. k = bit_length(activity) + offset,
// activity = (4|parent| + 2|up| + |up-left| + |up-right| + 4) >> 3 (parent = same orientation one level coarser at
// (x/2, y/2); the coarsest detail level has no parent: (6|up| + |up-left| + |up-right| + 4) >> 3). Rows depend only on the
// row above, never on the left neighbour. Best offset per band (-4..3) in the stream header. Unary part capped at 24
// (escape: 24 zeros + 16 raw bits). Stream mode 7: u8 offset + 4, var size, LSB-first bits.
static int g_rice = getenv("RICE") ? atoi(getenv("RICE")) : 0;
static inline int blen(unsigned v) { return v ? 32 - __builtin_clz(v) : 0; }
static inline int iabs16(int v) { return v < 0 ? -v : v; }
static void act_row(const int16_t* up, const int16_t* par, int w, int pw, uint8_t* kc) {
    for (int x = 0; x < w; x++) {
        int u = 0, ul = 0, ur = 0; if (up) { u = iabs16(up[x]); ul = x ? iabs16(up[x - 1]) : u; ur = x + 1 < w ? iabs16(up[x + 1]) : u; }
        int a = par ? (4 * iabs16(par[std::min(x >> 1, pw - 1)]) + 2 * u + ul + ur + 4) >> 3 : (6 * u + ul + ur + 4) >> 3;
        kc[x] = uint8_t(blen(unsigned(a))); }
}
struct BW { std::vector<uint8_t>& o; uint64_t acc = 0; int n = 0;
    void put(uint32_t v, int bits) { acc |= uint64_t(v) << n; n += bits; while (n >= 8) { o.push_back(uint8_t(acc)); acc >>= 8; n -= 8; } }
    void flush() { if (n) o.push_back(uint8_t(acc)); acc = 0; n = 0; } };
static inline int rice_cost(unsigned z, int k) { unsigned q = z >> k; return q < 24 ? int(q) + 1 + k : 40; }
static inline void rice_put(BW& bw, unsigned z, int k) { unsigned q = z >> k; if (q < 24) { bw.put(1u << q, int(q) + 1); if (k) bw.put(z & ((1u << k) - 1), k); } else { bw.put(0, 24); bw.put(z, 16); } }
struct BR { const uint8_t* p; const uint8_t* e; uint64_t acc = 0; int n = 0;
    inline void fill() { while (n <= 56) { acc |= uint64_t(p < e ? *p++ : 0) << n; n += 8; } }
    inline unsigned get(int bits) { unsigned v = unsigned(acc & ((1ull << bits) - 1)); acc >>= bits; n -= bits; return v; }
    inline unsigned rice(int k) { fill(); int q = acc ? __builtin_ctzll(acc) : 64;
        if (q < 24) { acc >>= q + 1; n -= q + 1; return (unsigned(q) << k) | (k ? get(k) : 0); } acc >>= 24; n -= 24; return get(16); } };
static inline bool rice_band(const BandIP& b, size_t bi) { return g_rice && bi > 0 && b.l + 1 >= g_rice; }
static void enc_rice(Out& o, const int16_t* P, int W, const std::vector<BandIP>& bs, size_t bi, std::vector<uint8_t>& kc, std::vector<uint8_t>& t) {
    const BandIP& b = bs[bi]; const BandIP* pb = bi >= 4 ? &bs[bi - 3] : nullptr; size_t n = (size_t)b.w * b.h; kc.resize(n);
    long long cost[8] = {0};
    for (int y = 0; y < b.h; y++) { const int16_t* r = brow((int16_t*)P, W, b, y); uint8_t* kr = kc.data() + (size_t)y * b.w;
        act_row(y ? brow((int16_t*)P, W, b, y - 1) : nullptr, pb ? brow((int16_t*)P, W, *pb, std::min(y >> 1, pb->h - 1)) : nullptr, b.w, pb ? pb->w : 0, kr);
        for (int x = 0; x < b.w; x++) { unsigned z = zz16(r[x]); for (int oo = 0; oo < 8; oo++) cost[oo] += rice_cost(z, std::clamp(kr[x] + oo - 4, 0, 15)); } }
    int bo = 0; for (int oo = 1; oo < 8; oo++) if (cost[oo] < cost[bo]) bo = oo;
    t.clear(); BW bw{t};
    for (int y = 0; y < b.h; y++) { const int16_t* r = brow((int16_t*)P, W, b, y); const uint8_t* kr = kc.data() + (size_t)y * b.w;
        for (int x = 0; x < b.w; x++) rice_put(bw, zz16(r[x]), std::clamp(kr[x] + bo - 4, 0, 15)); }
    bw.flush(); size_t o0 = o.b.size(); o.u8(7); o.u8(uint8_t(bo)); o.var(t.size()); o.raw(t.data(), t.size());
    if (g_stat) g_stat(g_sp, g_sl, g_sb, n, o.b.size() - o0, 0, 0);
}
static void dec_rice(In& in, int16_t* P, int W, const std::vector<BandIP>& bs, size_t bi, std::vector<uint8_t>& kc) {
    const BandIP& b = bs[bi]; const BandIP* pb = bi >= 4 ? &bs[bi - 3] : nullptr;
    if (in.u8() != 7) throw std::runtime_error("rice mode"); int off = int(in.u8()) - 4; size_t len = in.var(); BR br{in.take(len), nullptr}; br.e = br.p + len;
    kc.resize(b.w);
    for (int y = 0; y < b.h; y++) { int16_t* r = brow(P, W, b, y);
        act_row(y ? brow(P, W, b, y - 1) : nullptr, pb ? brow(P, W, *pb, std::min(y >> 1, pb->h - 1)) : nullptr, b.w, pb ? pb->w : 0, kc.data());
        for (int x = 0; x < b.w; x++) r[x] = unzz16(uint16_t(br.rice(std::clamp(kc[x] + off, 0, 15)))); }
}
// ---- CTX=n: every detail band coded by FSE4 over the full zigzag alphabet with n tables per band. The table of a
// coefficient = min(bit_length(activity), n - 1), activity as for Rice (act_row: parent + row above; the coarsest
// detail level: row above only). CTXP=1: parent only. The class is never coded: the symbols of each class go to
// their own FSE4 stream (var count + stream); the decoder unpacks all class streams of the band first, then walks
// the band in raster order, computes the class from already decoded values and takes the next symbol of that class.
static double g_tf = 0;   // time spent in the FSE4 stream decoder
static int g_ctx = getenv("CTX") ? std::min(16, atoi(getenv("CTX"))) : 0, g_ctxp = getenv("CTXP") ? atoi(getenv("CTXP")) : 0;
static inline bool ctx_band(size_t bi) { return g_ctx > 0 && bi > 0; }
// class row: branch-free, vectorised in int16 (activity < 2^13). class = min(bit_length(a), NT) = number of the
// thresholds 1, 2, 4, ... 2^(NT-1) that a reaches; NT = n - 1 is a template parameter so the compares unroll.
template <int NT> static void cls_row_t(const int16_t* up, const int16_t* par, int w, int pw, uint8_t* __restrict kc) {
    thread_local std::vector<int16_t> au, ap, aa; if ((int)au.size() < w + 2) { au.resize(w + 2); ap.resize(w + 1); aa.resize(w); }
    int16_t* __restrict A = aa.data(); int16_t* __restrict Pp = ap.data(); int16_t* __restrict Uu = au.data();
    if (up) { for (int x = 0; x < w; x++) Uu[x + 1] = int16_t(iabs16(up[x])); Uu[0] = Uu[1]; Uu[w + 1] = Uu[w]; }
    else for (int x = 0; x < w + 2; x++) Uu[x] = 0;
    if (par) { const int full = std::min(w, 2 * pw); for (int x = 0; x < full; x++) Pp[x] = int16_t(iabs16(par[x >> 1])); for (int x = full; x < w; x++) Pp[x] = int16_t(iabs16(par[pw - 1])); }
    const int16_t* __restrict U = Uu + 1;
    if (par && !g_ctxp) for (int x = 0; x < w; x++) A[x] = int16_t((4 * Pp[x] + 2 * U[x] + U[x - 1] + U[x + 1] + 4) >> 3);
    else if (par) for (int x = 0; x < w; x++) A[x] = Pp[x];
    else for (int x = 0; x < w; x++) A[x] = int16_t((6 * U[x] + U[x - 1] + U[x + 1] + 4) >> 3);
    for (int x = 0; x < w; x++) { int16_t a = A[x], c = 0;
        for (int t = 0; t < NT; t++) c = int16_t(c + (a >= int16_t(1 << t)));
        kc[x] = uint8_t(c); }
}
#if defined(__AVX512BW__) && defined(__AVX512VL__)
#include <immintrin.h>
// AVX-512BW class row: 32 coefficients per step in int16 (activity <= 8188). |up| into a padded buffer (edges
// replicated), |parent| loaded 16 at a time and duplicated to 32 lanes with one permute, class = number of
// thresholds 2^t (t < nt) reached, narrowed to bytes. Same result as cls_row_t.
static void cls_row_512(const int16_t* up, const int16_t* par, int w, int pw, uint8_t* kc, int nt) {
    thread_local std::vector<int16_t> au, ap; if ((int)au.size() < w + 66) { au.resize(w + 66); ap.resize(w + 64); }
    int16_t* Uu = au.data(); int16_t* Pp = ap.data();
    for (int x = 0; x < w; x += 32) { const __mmask32 m = w - x >= 32 ? ~0u : (1u << (w - x)) - 1;
        __m512i v = up ? _mm512_abs_epi16(_mm512_maskz_loadu_epi16(m, up + x)) : _mm512_setzero_si512(); _mm512_mask_storeu_epi16(Uu + 1 + x, m, v); }
    Uu[0] = Uu[1]; Uu[w + 1] = Uu[w];
    if (par) { const int full = std::min(w, 2 * pw); const __m512i dup = _mm512_set_epi16(15, 15, 14, 14, 13, 13, 12, 12, 11, 11, 10, 10, 9, 9, 8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
        for (int x = 0; x < full; x += 32) { const int np = std::min(16, pw - x / 2); const __mmask32 m = np >= 16 ? 0xffffu : (1u << np) - 1;
            __m512i p = _mm512_abs_epi16(_mm512_maskz_loadu_epi16(m, par + x / 2)); _mm512_storeu_si512((void*)(Pp + x), _mm512_permutexvar_epi16(dup, p)); }
        for (int x = full; x < w; x++) Pp[x] = int16_t(iabs16(par[pw - 1])); }
    const __m512i one = _mm512_set1_epi16(1), four = _mm512_set1_epi16(4);
    for (int x = 0; x < w; x += 32) { const __mmask32 m = w - x >= 32 ? ~0u : (1u << (w - x)) - 1;
        __m512i U = _mm512_loadu_si512((const void*)(Uu + 1 + x)), Ul = _mm512_loadu_si512((const void*)(Uu + x)), Ur = _mm512_loadu_si512((const void*)(Uu + 2 + x)), a;
        if (par) { __m512i P = _mm512_loadu_si512((const void*)(Pp + x));
            a = _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(P, 2), _mm512_slli_epi16(U, 1)), _mm512_add_epi16(_mm512_add_epi16(Ul, Ur), four)); }
        else a = _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16(U, 2), _mm512_slli_epi16(U, 1)), _mm512_add_epi16(Ul, Ur)), four);
        a = _mm512_srai_epi16(a, 3); __m512i c = _mm512_setzero_si512();
        for (int t = 0; t < nt; t++) c = _mm512_mask_add_epi16(c, _mm512_cmpge_epi16_mask(a, _mm512_set1_epi16(int16_t(1 << t))), c, one);
        _mm256_mask_storeu_epi8(kc + x, m, _mm512_cvtepi16_epi8(c)); }
}
#define PYR53_CLS512 1
#endif
#if defined(__AVX2__) && !defined(PYR53_CLS512)
#include <immintrin.h>
// AVX2 class row: 16 coefficients per step in int16. |up| into a padded buffer (edges replicated); |parent| 8 values
// widened to 16 lanes by unpacklo/hi with itself; class = number of thresholds 2^t (t < nt) reached; packs to bytes.
static void cls_row_256(const int16_t* up, const int16_t* par, int w, int pw, uint8_t* kc, int nt) {
    thread_local std::vector<int16_t> au, ap; if ((int)au.size() < w + 50) { au.resize(w + 50); ap.resize(w + 48); }
    int16_t* Uu = au.data(); int16_t* Pp = ap.data();
    if (up) { int x = 0; for (; x + 16 <= w; x += 16) _mm256_storeu_si256((__m256i*)(Uu + 1 + x), _mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(up + x))));
              for (; x < w; x++) Uu[1 + x] = int16_t(iabs16(up[x])); }
    else std::memset(Uu, 0, sizeof(int16_t) * (w + 2));
    Uu[0] = Uu[1]; Uu[w + 1] = Uu[w];
    if (par) { const int full = std::min(w, 2 * pw); int x = 0;
        for (; x + 16 <= full && x / 2 + 8 <= pw; x += 16) { __m128i p = _mm_abs_epi16(_mm_loadu_si128((const __m128i*)(par + x / 2)));
            _mm_storeu_si128((__m128i*)(Pp + x), _mm_unpacklo_epi16(p, p)); _mm_storeu_si128((__m128i*)(Pp + x + 8), _mm_unpackhi_epi16(p, p)); }
        for (; x < full; x++) Pp[x] = int16_t(iabs16(par[x >> 1]));
        for (x = full; x < w; x++) Pp[x] = int16_t(iabs16(par[pw - 1])); }
    const __m256i one = _mm256_set1_epi16(1), four = _mm256_set1_epi16(4); int x = 0;
    for (; x + 16 <= w; x += 16) {
        __m256i U = _mm256_loadu_si256((const __m256i*)(Uu + 1 + x)), Ul = _mm256_loadu_si256((const __m256i*)(Uu + x)), Ur = _mm256_loadu_si256((const __m256i*)(Uu + 2 + x)), a;
        if (par) { __m256i P = _mm256_loadu_si256((const __m256i*)(Pp + x));
            a = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(P, 2), _mm256_slli_epi16(U, 1)), _mm256_add_epi16(_mm256_add_epi16(Ul, Ur), four)); }
        else a = _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(U, 2), _mm256_slli_epi16(U, 1)), _mm256_add_epi16(Ul, Ur)), four);
        a = _mm256_srai_epi16(a, 3); __m256i c = _mm256_setzero_si256();
        for (int t = 0; t < nt; t++) c = _mm256_sub_epi16(c, _mm256_cmpgt_epi16(a, _mm256_set1_epi16(int16_t((1 << t) - 1))));
        __m128i b = _mm_packus_epi16(_mm256_castsi256_si128(c), _mm256_extracti128_si256(c, 1)); _mm_storeu_si128((__m128i*)(kc + x), b); }
    const int16_t* U = Uu + 1;
    for (; x < w; x++) { int a = par ? (4 * Pp[x] + 2 * U[x] + U[x - 1] + U[x + 1] + 4) >> 3 : (6 * U[x] + U[x - 1] + U[x + 1] + 4) >> 3;
        int c = 0; for (int t = 0; t < nt; t++) c += a >= (1 << t); kc[x] = uint8_t(c); }
    (void)one;
}
#define PYR53_CLS256 1
#endif
static void cls_row(const int16_t* up, const int16_t* par, int w, int pw, uint8_t* kc) {
#ifdef PYR53_CLS512
    if (!g_ctxp) return cls_row_512(up, par, w, pw, kc, g_ctx - 1);
#endif
#ifdef PYR53_CLS256
    if (!g_ctxp) return cls_row_256(up, par, w, pw, kc, g_ctx - 1);
#endif
    switch (g_ctx - 1) {
        case 1: return cls_row_t<1>(up, par, w, pw, kc); case 2: return cls_row_t<2>(up, par, w, pw, kc); case 3: return cls_row_t<3>(up, par, w, pw, kc);
        case 4: return cls_row_t<4>(up, par, w, pw, kc); case 5: return cls_row_t<5>(up, par, w, pw, kc); case 6: return cls_row_t<6>(up, par, w, pw, kc);
        case 7: return cls_row_t<7>(up, par, w, pw, kc); case 8: return cls_row_t<8>(up, par, w, pw, kc); case 9: return cls_row_t<9>(up, par, w, pw, kc);
        case 10: return cls_row_t<10>(up, par, w, pw, kc); case 11: return cls_row_t<11>(up, par, w, pw, kc); case 12: return cls_row_t<12>(up, par, w, pw, kc);
        default: throw std::runtime_error("CTX must be 2..13"); }
}
// Walk a row in class order with 4 independent pointer chains: the row is cut into 4 segments, the class counts of
// each segment give each segment its own starting pointers, and the 4 segments advance together (one pointer chain
// through memory would serialise on store-to-load forwarding).
template <class T, class F> static inline void walk4(const uint8_t* __restrict kc, int w, int nc, T** ptr, F f) {
    const int seg = (w + 3) / 4; int s[5]; for (int j = 0; j < 5; j++) s[j] = std::min(w, j * seg);
    T* lp[4][16];
    for (int k = 0; k < nc; k++) lp[0][k] = ptr[k];
    for (int j = 1; j < 4; j++) for (int k = 0; k < nc; k++) { int c = 0; for (int x = s[j - 1]; x < s[j]; x++) c += kc[x] == k; lp[j][k] = lp[j - 1][k] + c; }
    for (int k = 0; k < nc; k++) { int c = 0; for (int x = s[3]; x < s[4]; x++) c += kc[x] == k; ptr[k] = lp[3][k] + c; }
    const int n3 = s[4] - s[3];   // the last segment is the shortest
    for (int i = 0; i < n3; i++) { const int x0 = i, x1 = seg + i, x2 = 2 * seg + i, x3 = 3 * seg + i;
        f(x0, lp[0][kc[x0]]++); f(x1, lp[1][kc[x1]]++); f(x2, lp[2][kc[x2]]++); f(x3, lp[3][kc[x3]]++); }
    for (int j = 0; j < 3; j++) for (int x = s[j] + n3; x < s[j + 1]; x++) f(x, lp[j][kc[x]]++);
}
#if defined(__AVX512VBMI2__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#include <immintrin.h>
// AVX-512 VBMI2: 32 coefficients per step. Encoder: per class, compress-store the lanes of that class into its stream
// (vpcompressw); decoder: per class, expand-load the next popcount(mask) symbols of its stream into those lanes
// (vpexpandw). kc must have 32 bytes of padding set to 0xff (matches no class).
static inline void row_put_simd(const uint8_t* kc, int w, int nc, uint16_t** ptr, const int16_t* r) {
    for (int x = 0; x < w; x += 32) { const int nv = std::min(32, w - x); const __mmask32 valid = nv == 32 ? ~0u : (1u << nv) - 1;
        __m512i v = _mm512_maskz_loadu_epi16(valid, r + x); __m512i z = _mm512_xor_si512(_mm512_slli_epi16(v, 1), _mm512_srai_epi16(v, 15));
        __m256i kv = _mm256_loadu_si256((const __m256i*)(kc + x));
        for (int k = 0; k < nc; k++) { __mmask32 m = _mm256_cmpeq_epi8_mask(kv, _mm256_set1_epi8(char(k))) & valid;
            _mm512_mask_compressstoreu_epi16(ptr[k], m, z); ptr[k] += __builtin_popcount(m); } }
}
static inline void row_get_simd(const uint8_t* kc, int w, int nc, const uint16_t** ptr, int16_t* r) {
    for (int x = 0; x < w; x += 32) { const int nv = std::min(32, w - x); const __mmask32 valid = nv == 32 ? ~0u : (1u << nv) - 1;
        __m256i kv = _mm256_loadu_si256((const __m256i*)(kc + x)); __m512i z = _mm512_setzero_si512();
        for (int k = 0; k < nc; k++) { __mmask32 m = _mm256_cmpeq_epi8_mask(kv, _mm256_set1_epi8(char(k))) & valid;
            z = _mm512_mask_expandloadu_epi16(z, m, ptr[k]); ptr[k] += __builtin_popcount(m); }
        __m512i v = _mm512_xor_si512(_mm512_srli_epi16(z, 1), _mm512_sub_epi16(_mm512_setzero_si512(), _mm512_and_si512(z, _mm512_set1_epi16(1))));
        _mm512_mask_storeu_epi16(r + x, valid, v); }
}
#define PYR53_SIMD_WALK 1
#endif
// ---- CTXSW=1 (default with CTX): no class streams. One FSE4 bitstream per band, 4 interleaved states shared by all
// class tables: every table of the band has the same tableLog, so a state is valid in any of them, and each symbol is
// coded with the table of its class (encoder backwards, decoder forwards; class rows are computed before the row is
// decoded since they never use the left neighbour). Header: u8 tableLog, u16 mask of present classes, NCount of each.
static int g_ctxsw = getenv("CTXSW") ? atoi(getenv("CTXSW")) : 1;
static bool build_dtable(const short* norm, unsigned mx, unsigned tl, uint32_t* T) {   // as fse4_dec: flat u32 entries
    thread_local std::vector<uint16_t> nxt(1024);
    const uint32_t ts = 1u << tl, mask = ts - 1, step = (ts >> 1) + (ts >> 3) + 3; uint32_t hi = ts - 1;
    for (unsigned s = 0; s <= mx; ++s) { if (norm[s] == -1) { T[hi--] = s; nxt[s] = 1; } else nxt[s] = uint16_t(norm[s]); }
    uint32_t pos = 0;
    for (unsigned s = 0; s <= mx; ++s) for (int k = 0; k < norm[s]; ++k) { T[pos] = s; pos = (pos + step) & mask; while (pos > hi) pos = (pos + step) & mask; }
    if (pos) return false;
    for (uint32_t u = 0; u < ts; ++u) { uint32_t s = T[u], ns = nxt[s]++, nb = tl - bwv(ns) + 1; T[u] = (((ns << nb) - ts) & 0xffff) | nb << 16 | s << 20; }
    return true;
}
// encode symbols s[0..n) whose classes are c[0..n); nc classes
static void enc_ctxsw_stream(Out& o, const uint16_t* s, const uint8_t* c, size_t n, int nc, std::vector<uint8_t>& tmp) {
    thread_local std::vector<unsigned> cnt; cnt.assign((size_t)nc * 1024, 0); unsigned nk[16] = {0}, mx[16] = {0};
    for (size_t i = 0; i < n; ++i) { if (s[i] > 1023) throw std::runtime_error("symbol > 1023"); cnt[c[i] * 1024 + s[i]]++; nk[c[i]]++; }
    unsigned present = 0, tl = 5; static const unsigned ctl = getenv("CTXTL") ? atoi(getenv("CTXTL")) : g_tl;
    const unsigned tcap = std::min(ctl, std::max(9u, bwv(uint32_t(n)) - 1 - 4));
    for (int k = 0; k < nc; k++) { if (!nk[k]) continue; present |= 1u << k; unsigned* ck = &cnt[k * 1024];
        int distinct = 0; for (unsigned v = 0; v < 1024; ++v) if (ck[v]) { mx[k] = v; distinct++; }
        if (distinct == 1) { unsigned v = mx[k] ? 0 : 1; ck[v] = 1; nk[k]++; mx[k] = std::max(mx[k], v); }   // FSE needs >= 2 symbols
        tl = std::max(tl, FSE_optimalTableLog(tcap, nk[k], mx[k])); }
    tmp.resize(n * 2 + 1024 + 600 * nc); size_t h = 0; uint8_t* dst = tmp.data(); const size_t cap = tmp.size();
    dst[h++] = uint8_t(tl); dst[h++] = uint8_t(present); dst[h++] = uint8_t(present >> 8);
    thread_local std::vector<FSE_CTable> ct(16 * FSE_CTABLE_SIZE_U32(13, 1023)); const size_t cts = FSE_CTABLE_SIZE_U32(13, 1023);
    const void* stT[16]; const void* sTT[16];
    for (int k = 0; k < nc; k++) { if (!(present >> k & 1)) continue; short norm[1024];
        if (FSE_isError(FSE_normalizeCount(norm, tl, &cnt[k * 1024], nk[k], mx[k]))) throw std::runtime_error("normalize");
        size_t hh = FSE_writeNCount(dst + h, cap - h, norm, mx[k], tl); if (FSE_isError(hh)) throw std::runtime_error("ncount"); h += hh;
        FSE_CTable* t = &ct[k * cts]; if (FSE_isError(FSE_buildCTableU16(t, norm, mx[k], tl))) throw std::runtime_error("ctable");
        FSE_CState_t tmpst; FSE_initCState(&tmpst, t); stT[k] = tmpst.stateTable; sTT[k] = tmpst.symbolTT; }
    BIT_CStream_t bc; if (FSE_isError(BIT_initCStream(&bc, dst + h, cap - h))) throw std::runtime_error("bitstream");
    const size_t L = std::min<size_t>(n, 4); FSE_CState_t st[4]; size_t i = n;
    for (size_t j = 0; j < L; ++j) { --i; FSE_initCState2(&st[i & 3], &ct[c[i] * cts], s[i]); }
#define ENC1(q) { FSE_CState_t& S_ = st[(q) & 3]; S_.stateTable = stT[c[q]]; S_.symbolTT = sTT[c[q]]; FSE_encodeSymbol(&bc, &S_, s[q]); }
    while (i > 0 && (i & 3)) { --i; ENC1(i); if ((i & 3) == 0) BIT_flushBits(&bc); }
    for (; i >= 4; i -= 4) { ENC1(i - 1) ENC1(i - 2) ENC1(i - 3) ENC1(i - 4) BIT_flushBits(&bc); }
#undef ENC1
    for (size_t k = L; k-- > 0;) FSE_flushCState(&bc, &st[k]);
    size_t cs = BIT_closeCStream(&bc); if (!cs) throw std::runtime_error("overflow");
    o.u8(8); o.var(h + cs); o.raw(tmp.data(), h + cs);
}
struct CtxDec { BIT_DStream_t bd; uint32_t st[4]; const uint32_t* T[16]; size_t i = 0; std::vector<uint32_t> tab; unsigned tl = 0; };
static void dec_ctxsw_init(In& in, CtxDec& d, int nc) {
    if (in.u8() != 8) throw std::runtime_error("ctx mode"); size_t len = in.var(); const uint8_t* src = in.take(len); size_t h = 0;
    if (len < 3) throw std::runtime_error("ctx header"); unsigned tl = src[h++]; unsigned present = src[h] | src[h + 1] << 8; h += 2;
    if (tl < 5 || tl > 13) throw std::runtime_error("ctx tl"); d.tab.resize((size_t)nc << tl); d.tl = tl;
    for (int k = 0; k < nc; k++) { d.T[k] = nullptr; if (!(present >> k & 1)) continue; short norm[1024]; unsigned mx = 1023, tk;
        size_t hh = FSE_readNCount(norm, &mx, &tk, src + h, len - h); if (FSE_isError(hh) || tk != tl) throw std::runtime_error("ctx ncount"); h += hh;
        uint32_t* T = &d.tab[(size_t)k << tl]; if (!build_dtable(norm, mx, tl, T)) throw std::runtime_error("ctx spread"); d.T[k] = T; }
    if (FSE_isError(BIT_initDStream(&d.bd, src + h, len - h))) throw std::runtime_error("ctx bitstream");
    for (int k = 0; k < 4; ++k) { d.st[k] = uint32_t(BIT_readBits(&d.bd, tl)); BIT_reloadDStream(&d.bd); }   // as fse4_dec (n >= 4 here)
    d.i = 0;
}
// decode the next w symbols (classes kc) straight into the row r (un-zigzagged). Symbol i always uses state i & 3;
// the four states are copied into registers rotated so that L0 belongs to the row's first symbol. The bit container is
// refilled before every 4 symbols (<= 4 * 13 bits read between refills), which does not change the values read.
static inline void dec_ctxsw_row(CtxDec& d, const uint8_t* kc, int w, int16_t* r) {
    const size_t i0 = d.i; uint32_t L0 = d.st[i0 & 3], L1 = d.st[(i0 + 1) & 3], L2 = d.st[(i0 + 2) & 3], L3 = d.st[(i0 + 3) & 3];
    BIT_DStream_t bd = d.bd; int x = 0;
    const uint32_t* const* T = d.T;
#define DEC1(Lk, x) { const uint32_t e = T[kc[x]][Lk]; r[x] = unzz16(uint16_t(e >> 20)); Lk = (e & 0xffff) + uint32_t(BIT_readBits(&bd, (e >> 16) & 15)); }
    for (; x + 4 <= w; x += 4) { BIT_reloadDStream(&bd); DEC1(L0, x) DEC1(L1, x + 1) DEC1(L2, x + 2) DEC1(L3, x + 3) }
    const int t = w - x; if (t) { BIT_reloadDStream(&bd); DEC1(L0, x) if (t > 1) DEC1(L1, x + 1) if (t > 2) DEC1(L2, x + 2) }
#undef DEC1
    d.st[i0 & 3] = L0; d.st[(i0 + 1) & 3] = L1; d.st[(i0 + 2) & 3] = L2; d.st[(i0 + 3) & 3] = L3; d.bd = bd; d.i = i0 + w;
}
static void enc_ctxsw(Out& o, const int16_t* P, int W, const std::vector<BandIP>& bs, size_t bi, std::vector<uint8_t>& t) {
    const BandIP& b = bs[bi]; const BandIP* pb = bi >= 4 ? &bs[bi - 3] : nullptr; const size_t n = (size_t)b.w * b.h;
    thread_local std::vector<uint16_t> z; thread_local std::vector<uint8_t> kc; z.resize(n); kc.resize(n + 32);
    for (int y = 0; y < b.h; y++) { const int16_t* r = brow((int16_t*)P, W, b, y); uint8_t* kr = &kc[(size_t)y * b.w];
        cls_row(y ? brow((int16_t*)P, W, b, y - 1) : nullptr, pb ? brow((int16_t*)P, W, *pb, std::min(y >> 1, pb->h - 1)) : nullptr, b.w, pb ? pb->w : 0, kr);
        uint16_t* zr = &z[(size_t)y * b.w]; for (int x = 0; x < b.w; x++) zr[x] = zz16(r[x]); }
    if (n < 4) { o.u8(0); o.raw(z.data(), n * 2); return; }
    size_t ne = 0; for (size_t i = 0; i < n; ++i) ne += z[i] >= 1023;   // escapes: symbol 1023 + remainder list (raster order)
    o.var(ne); if (ne) for (size_t i = 0; i < n; ++i) if (z[i] >= 1023) { o.var(z[i] - 1023u); z[i] = 1023; }
    enc_ctxsw_stream(o, z.data(), kc.data(), n, g_ctx, t);
}
static void dec_ctxsw(In& in, int16_t* P, int W, const std::vector<BandIP>& bs, size_t bi) {
    const BandIP& b = bs[bi]; const BandIP* pb = bi >= 4 ? &bs[bi - 3] : nullptr; const size_t n = (size_t)b.w * b.h;
    if (n < 4) { if (in.u8() != 0) throw std::runtime_error("ctx raw"); const uint8_t* q = in.take(n * 2); for (size_t k = 0; k < n; k++) { uint16_t v; memcpy(&v, q + 2 * k, 2); brow(P, W, b, int(k / b.w))[k % b.w] = unzz16(v); } return; }
    thread_local CtxDec d; thread_local std::vector<uint8_t> kc; kc.resize(b.w + 32);
    size_t ne = in.var(); if (ne > n) throw std::runtime_error("escapes"); thread_local std::vector<uint32_t> ex; ex.resize(ne);
    for (auto& e : ex) { e = uint32_t(in.var()); if (e + 1023u > 65535u) throw std::runtime_error("escape value"); } size_t je = 0;
    dec_ctxsw_init(in, d, g_ctx);
    for (int y = 0; y < b.h; y++) { int16_t* r = brow(P, W, b, y);
        cls_row(y ? brow(P, W, b, y - 1) : nullptr, pb ? brow(P, W, *pb, std::min(y >> 1, pb->h - 1)) : nullptr, b.w, pb ? pb->w : 0, kc.data());
        dec_ctxsw_row(d, kc.data(), b.w, r);
        if (je < ne) for (int x = 0; x < b.w; x++) if (r[x] == -512) r[x] = unzz16(uint16_t(1023 + ex[je++])); }   // -512 = unzz(1023)
    if (je != ne) throw std::runtime_error("escape count");
}
// ---- CTXJ=1 (off by default: no speed gain measured): a detail band of Y, U and V in ONE bitstream, as hlc mode 7: symbol order
// Y_i U_i V_i Y_i+1 ..., 4 states per plane (state of plane p for sample i: i & 3), every plane its own class tables
// (one tableLog per plane). 12 independent state chains per sample for the out-of-order core. The decoder refills the
// bit container once per sample (<= 3 x 13 bits). Bands are visited band-major (LL of the 3 planes, then each detail
// band for Y, U, V together); a band only needs its own parent band, decoded before it.
static int g_ctxj = getenv("CTXJ") ? atoi(getenv("CTXJ")) : 0;
static void enc_ctxj(Out& o, int16_t* const p[3], int W, const std::vector<BandIP>& bs, size_t bi, std::vector<uint8_t>& tmp) {
    const BandIP& b = bs[bi]; const BandIP* pb = bi >= 4 ? &bs[bi - 3] : nullptr; const size_t n = (size_t)b.w * b.h; const int nc = g_ctx;
    thread_local std::vector<uint16_t> z[3]; thread_local std::vector<uint8_t> kc[3];
    for (int q = 0; q < 3; q++) { z[q].resize(n); kc[q].resize(n + 32);
        for (int y = 0; y < b.h; y++) { const int16_t* r = brow(p[q], W, b, y);
            cls_row(y ? brow(p[q], W, b, y - 1) : nullptr, pb ? brow(p[q], W, *pb, std::min(y >> 1, pb->h - 1)) : nullptr, b.w, pb ? pb->w : 0, &kc[q][(size_t)y * b.w]);
            uint16_t* zr = &z[q][(size_t)y * b.w]; for (int x = 0; x < b.w; x++) zr[x] = zz16(r[x]); } }
    if (n < 4) { o.u8(0); for (int q = 0; q < 3; q++) o.raw(z[q].data(), n * 2); return; }
    thread_local std::vector<unsigned> cnt; thread_local std::vector<FSE_CTable> ct(48 * FSE_CTABLE_SIZE_U32(13, 1023)); const size_t cts = FSE_CTABLE_SIZE_U32(13, 1023);
    static const unsigned ctl = getenv("CTXTL") ? atoi(getenv("CTXTL")) : g_tl; const unsigned tcap = std::min(ctl, std::max(9u, bwv(uint32_t(n)) - 1 - 4));
    tmp.resize(n * 6 + 2048 + 1800 * nc); uint8_t* dst = tmp.data(); const size_t cap = tmp.size(); size_t h = 0;
    const void* stT[3][16]; const void* sTT[3][16]; FSE_CTable* CT[3][16];
    for (int q = 0; q < 3; q++) { cnt.assign((size_t)nc * 1024, 0); unsigned nk[16] = {0}, mx[16] = {0}, present = 0, tl = 5;
        for (size_t i = 0; i < n; ++i) { if (z[q][i] > 1023) throw std::runtime_error("symbol > 1023"); cnt[kc[q][i] * 1024 + z[q][i]]++; nk[kc[q][i]]++; }
        for (int k = 0; k < nc; k++) { if (!nk[k]) continue; present |= 1u << k; unsigned* ck = &cnt[k * 1024]; int distinct = 0;
            for (unsigned v = 0; v < 1024; ++v) if (ck[v]) { mx[k] = v; distinct++; }
            if (distinct == 1) { unsigned v = mx[k] ? 0 : 1; ck[v] = 1; nk[k]++; mx[k] = std::max(mx[k], v); }
            tl = std::max(tl, FSE_optimalTableLog(tcap, nk[k], mx[k])); }
        dst[h++] = uint8_t(tl); dst[h++] = uint8_t(present); dst[h++] = uint8_t(present >> 8);
        for (int k = 0; k < nc; k++) { if (!(present >> k & 1)) continue; short norm[1024];
            if (FSE_isError(FSE_normalizeCount(norm, tl, &cnt[k * 1024], nk[k], mx[k]))) throw std::runtime_error("normalize");
            size_t hh = FSE_writeNCount(dst + h, cap - h, norm, mx[k], tl); if (FSE_isError(hh)) throw std::runtime_error("ncount"); h += hh;
            FSE_CTable* t = &ct[(q * 16 + k) * cts]; if (FSE_isError(FSE_buildCTableU16(t, norm, mx[k], tl))) throw std::runtime_error("ctable");
            FSE_CState_t tmpst; FSE_initCState(&tmpst, t); stT[q][k] = tmpst.stateTable; sTT[q][k] = tmpst.symbolTT; CT[q][k] = t; } }
    BIT_CStream_t bc; if (FSE_isError(BIT_initCStream(&bc, dst + h, cap - h))) throw std::runtime_error("bitstream");
    FSE_CState_t st[3][4]; size_t i = n;
    for (size_t j = 0; j < 4; ++j) { --i; for (int q = 0; q < 3; q++) FSE_initCState2(&st[q][i & 3], CT[q][kc[q][i]], z[q][i]); }
    while (i > 0) { --i; const int l = int(i & 3);
        for (int q = 3; q-- > 0;) { FSE_CState_t& S_ = st[q][l]; const int c = kc[q][i]; S_.stateTable = stT[q][c]; S_.symbolTT = sTT[q][c]; FSE_encodeSymbol(&bc, &S_, z[q][i]); }
        BIT_flushBits(&bc); }
    for (int k = 4; k-- > 0;) for (int q = 3; q-- > 0;) FSE_flushCState(&bc, &st[q][k]);
    size_t cs = BIT_closeCStream(&bc); if (!cs) throw std::runtime_error("overflow");
    o.u8(9); o.var(h + cs); o.raw(tmp.data(), h + cs);
}
struct CtxDec3 { BIT_DStream_t bd; uint32_t st[3][4]; const uint32_t* T[3][16]; size_t i = 0; std::vector<uint32_t> tab; };
static void dec_ctxj(In& in, int16_t* const p[3], int W, const std::vector<BandIP>& bs, size_t bi) {
    const BandIP& b = bs[bi]; const BandIP* pb = bi >= 4 ? &bs[bi - 3] : nullptr; const size_t n = (size_t)b.w * b.h; const int nc = g_ctx;
    if (n < 4) { if (in.u8() != 0) throw std::runtime_error("ctx raw"); for (int q = 0; q < 3; q++) { const uint8_t* qq = in.take(n * 2);
            for (size_t k = 0; k < n; k++) { uint16_t v; memcpy(&v, qq + 2 * k, 2); brow(p[q], W, b, int(k / b.w))[k % b.w] = unzz16(v); } } return; }
    if (in.u8() != 9) throw std::runtime_error("ctxj mode"); size_t len = in.var(); const uint8_t* src = in.take(len); size_t h = 0;
    thread_local CtxDec3 d; d.tab.resize((size_t)3 * nc << 13);
    for (int q = 0; q < 3; q++) { if (h + 3 > len) throw std::runtime_error("ctxj header"); unsigned tl = src[h++]; unsigned present = src[h] | src[h + 1] << 8; h += 2;
        if (tl < 5 || tl > 13) throw std::runtime_error("ctx tl");
        for (int k = 0; k < nc; k++) { d.T[q][k] = nullptr; if (!(present >> k & 1)) continue; short norm[1024]; unsigned mx = 1023, tk;
            size_t hh = FSE_readNCount(norm, &mx, &tk, src + h, len - h); if (FSE_isError(hh) || tk != tl) throw std::runtime_error("ctx ncount"); h += hh;
            uint32_t* T = &d.tab[((size_t)q * nc + k) << 13]; if (!build_dtable(norm, mx, tl, T)) throw std::runtime_error("ctx spread"); d.T[q][k] = T; } }
    if (FSE_isError(BIT_initDStream(&d.bd, src + h, len - h))) throw std::runtime_error("ctx bitstream");
    // initial states: read in the reverse order of the encoder's flush; tableLog of plane q = header byte (stored again below)
    unsigned tlq[3]; { size_t hq = 0; for (int q = 0; q < 3; q++) { tlq[q] = src[hq]; unsigned present = src[hq + 1] | src[hq + 2] << 8; hq += 3;
            for (int k = 0; k < nc; k++) if (present >> k & 1) { short norm[1024]; unsigned mx = 1023, tk; hq += FSE_readNCount(norm, &mx, &tk, src + hq, len - hq); } } }
    for (int k = 0; k < 4; ++k) for (int q = 0; q < 3; q++) { d.st[q][k] = uint32_t(BIT_readBits(&d.bd, tlq[q])); BIT_reloadDStream(&d.bd); }
    thread_local std::vector<uint8_t> kc[3]; for (int q = 0; q < 3; q++) kc[q].resize(b.w + 32);
    size_t i = 0;
    for (int y = 0; y < b.h; y++) {
        int16_t* r0 = brow(p[0], W, b, y); int16_t* r1 = brow(p[1], W, b, y); int16_t* r2 = brow(p[2], W, b, y);
        for (int q = 0; q < 3; q++) cls_row(y ? brow(p[q], W, b, y - 1) : nullptr, pb ? brow(p[q], W, *pb, std::min(y >> 1, pb->h - 1)) : nullptr, b.w, pb ? pb->w : 0, kc[q].data());
        const uint8_t* k0 = kc[0].data(); const uint8_t* k1 = kc[1].data(); const uint8_t* k2 = kc[2].data();
        uint32_t A0 = d.st[0][i & 3], A1 = d.st[0][(i + 1) & 3], A2 = d.st[0][(i + 2) & 3], A3 = d.st[0][(i + 3) & 3];
        uint32_t B0 = d.st[1][i & 3], B1 = d.st[1][(i + 1) & 3], B2 = d.st[1][(i + 2) & 3], B3 = d.st[1][(i + 3) & 3];
        uint32_t C0 = d.st[2][i & 3], C1 = d.st[2][(i + 1) & 3], C2 = d.st[2][(i + 2) & 3], C3 = d.st[2][(i + 3) & 3];
        BIT_DStream_t bd = d.bd; const uint32_t* const* TY = d.T[0]; const uint32_t* const* TU = d.T[1]; const uint32_t* const* TV = d.T[2];
#define D1(Tq, kq, rq, Lk, x) { const uint32_t e = Tq[kq[x]][Lk]; rq[x] = unzz16(uint16_t(e >> 20)); Lk = (e & 0xffff) + uint32_t(BIT_readBits(&bd, (e >> 16) & 15)); }
#define SAMPLE(La, Lb, Lc, x) { BIT_reloadDStream(&bd); D1(TY, k0, r0, La, x) D1(TU, k1, r1, Lb, x) D1(TV, k2, r2, Lc, x) }
        int x = 0;
        for (; x + 4 <= b.w; x += 4) { SAMPLE(A0, B0, C0, x) SAMPLE(A1, B1, C1, x + 1) SAMPLE(A2, B2, C2, x + 2) SAMPLE(A3, B3, C3, x + 3) }
        const int t = b.w - x; if (t) { SAMPLE(A0, B0, C0, x) if (t > 1) SAMPLE(A1, B1, C1, x + 1) if (t > 2) SAMPLE(A2, B2, C2, x + 2) }
#undef SAMPLE
#undef D1
        d.st[0][i & 3] = A0; d.st[0][(i + 1) & 3] = A1; d.st[0][(i + 2) & 3] = A2; d.st[0][(i + 3) & 3] = A3;
        d.st[1][i & 3] = B0; d.st[1][(i + 1) & 3] = B1; d.st[1][(i + 2) & 3] = B2; d.st[1][(i + 3) & 3] = B3;
        d.st[2][i & 3] = C0; d.st[2][(i + 1) & 3] = C1; d.st[2][(i + 2) & 3] = C2; d.st[2][(i + 3) & 3] = C3;
        d.bd = bd; i += b.w; }
}
struct CtxBuf { std::vector<std::vector<uint16_t>> c; std::vector<uint8_t> kc; std::vector<size_t> pos; };
static int g_prectx = getenv("PRECTX") ? atoi(getenv("PRECTX")) : 0;
static int g_hoct = getenv("HOCT") ? atoi(getenv("HOCT")) : 1;

static inline uint8_t cls_of_act(int a, int nc) {
    if (a <= 0) return 0;
    const int b = 32 - __builtin_clz(uint32_t(a));
    if (!g_hoct) return uint8_t(std::min(b, nc - 1));
    int c;
    if (b == 1) c = 1;
    else if (b == 2) c = a; // 2 or 3
    else c = 2 * b - 2 + ((a >> (b - 2)) & 1);
    return uint8_t(std::min(c, nc - 1));
}

// Pre-band row class computation (NO left, NO up from current band!):
// Uses: 3 parent orientations (with 2x2 child-aware neighbor interpolation), already-decoded same-level siblings (3x3 smoothed),
// and when g_prectx == 2 and pi > 0, already-decoded Y plane at the exact same (lev, b) (3x3 smoothed).
// Precompute 16-bit abs-smoothed 3x3 row: out[x] = (4*|c[x]| + |u[x]| + |d[x]| + |c[x-1]| + |c[x+1]| + 4) >> 3
static inline void sm3_row_vec(const int16_t* u, const int16_t* c, const int16_t* d, int w, int16_t* out) {
    auto a16 = [](int16_t v) -> int { return v < 0 ? -int(v) : int(v); };
    if (w <= 0) return;
    out[0] = int16_t((5 * a16(c[0]) + a16(u[0]) + a16(d[0]) + a16(c[w > 1 ? 1 : 0]) + 4) >> 3);
    int x = 1;
#if defined(__AVX2__)
    const __m256i k4 = _mm256_set1_epi16(4);
    for (; x + 16 < w; x += 16) {
        const __m256i vc = _mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(c + x)));
        const __m256i vl = _mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(c + x - 1)));
        const __m256i vr = _mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(c + x + 1)));
        const __m256i vu = _mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(u + x)));
        const __m256i vd = _mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(d + x)));
        __m256i sum = _mm256_add_epi16(_mm256_slli_epi16(vc, 2), _mm256_add_epi16(_mm256_add_epi16(vl, vr), _mm256_add_epi16(vu, vd)));
        _mm256_storeu_si256((__m256i*)(out + x), _mm256_srli_epi16(_mm256_add_epi16(sum, k4), 3));
    }
#endif
    for (; x < w; x++) {
        int xl = x - 1, xr = std::min(w - 1, x + 1);
        out[x] = int16_t((4 * a16(c[x]) + a16(u[x]) + a16(d[x]) + a16(c[xl]) + a16(c[xr]) + 4) >> 3);
    }
}

// Precompute child-aware 2x2 quad parent row of width w into out[0..w-1]:
// For child x = 2*px (even): (4*|c[px]| + 2*|c[px-1]| + 2*|v[px]| + 4) >> 3  (if w0==4) or (2*|c| + |c_l| + |v| + 2) >> 2
// For child x = 2*px+1 (odd): (4*|c[px]| + 2*|c[px+1]| + 2*|v[px]| + 4) >> 3
static inline void quad_par_row_vec(const int16_t* pc, const int16_t* pv, int pw, int w, bool own, int16_t* out) {
    auto a16 = [](int16_t v) -> int { return v < 0 ? -int(v) : int(v); };
    int x = 0;
    // Handle left edge x = 0, 1 scalar
    for (; x < std::min(2, w); x++) {
        int px = std::min(x >> 1, pw - 1), pxn = std::clamp(px + ((x & 1) ? 1 : -1), 0, pw - 1);
        int c = a16(pc[px]), h = a16(pc[pxn]), v = a16(pv[px]);
        out[x] = int16_t(own ? ((4 * c + 2 * h + 2 * v + 4) >> 3) : ((2 * c + h + v + 2) >> 2));
    }
#if defined(__AVX2__)
    // Vectorized main loop: process 16 parent pixels -> 32 child pixels per iter!
    const __m256i k2 = _mm256_set1_epi16(2), k4 = _mm256_set1_epi16(4);
    for (; x + 32 <= w && (x >> 1) + 17 <= pw; x += 32) {
        const int px = x >> 1;
        const __m256i vc = _mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(pc + px)));
        const __m256i vl = _mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(pc + px - 1)));
        const __m256i vr = _mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(pc + px + 1)));
        const __m256i vv = _mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(pv + px)));
        __m256i ev, od;
        if (own) {
            const __m256i base = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(vc, 2), _mm256_slli_epi16(vv, 1)), k4);
            ev = _mm256_srli_epi16(_mm256_add_epi16(base, _mm256_slli_epi16(vl, 1)), 3);
            od = _mm256_srli_epi16(_mm256_add_epi16(base, _mm256_slli_epi16(vr, 1)), 3);
        } else {
            const __m256i base = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(vc, 1), vv), k2);
            ev = _mm256_srli_epi16(_mm256_add_epi16(base, vl), 2);
            od = _mm256_srli_epi16(_mm256_add_epi16(base, vr), 2);
        }
        // Interleave ev and od into 32 consecutive int16 children
        const __m256i lo = _mm256_unpacklo_epi16(ev, od);
        const __m256i hi = _mm256_unpackhi_epi16(ev, od);
        const __m256i r0 = _mm256_permute2x128_si256(lo, hi, 0x20);
        const __m256i r1 = _mm256_permute2x128_si256(lo, hi, 0x31);
        _mm256_storeu_si256((__m256i*)(out + x), r0);
        _mm256_storeu_si256((__m256i*)(out + x + 16), r1);
    }
#endif
    for (; x < w; x++) {
        int px = std::min(x >> 1, pw - 1), pxn = std::clamp(px + ((x & 1) ? 1 : -1), 0, pw - 1);
        int c = a16(pc[px]), h = a16(pc[pxn]), v = a16(pv[px]);
        out[x] = int16_t(own ? ((4 * c + 2 * h + 2 * v + 4) >> 3) : ((2 * c + h + v + 2) >> 2));
    }
}

static void cls_row_pre(int16_t* const p[3], int pi, int W, const std::vector<BandIP>& bs, size_t bi, int y, int nc, uint8_t* kc) {
    const BandIP& b = bs[bi];
    const int w = b.w, h = b.h;
    const int ori = int((bi - 1) % 3);
    const size_t grp = bi - size_t(ori);
    const bool has_par = (grp >= 4);
    const bool use_y = (g_prectx == 2 && pi > 0);
    const int16_t* P = p[pi];

    thread_local std::vector<int16_t> bq0, bq1, bq2, bs0, bs1, bys;
    const int sz = w + 32;
    if ((int)bq0.size() < sz) { bq0.resize(sz); bq1.resize(sz); bq2.resize(sz); bs0.resize(sz); bs1.resize(sz); bys.resize(sz); }

    const int dy = (y & 1) ? 1 : -1;
    if (has_par) {
        const size_t pgrp = grp - 3;
        const int o1 = (ori == 0) ? 1 : 0, o2 = (ori == 2) ? 1 : 2;
        const BandIP& b0 = bs[pgrp + size_t(ori)], &b1 = bs[pgrp + size_t(o1)], &b2 = bs[pgrp + size_t(o2)];
        int py0 = std::min(y >> 1, b0.h - 1), py0n = std::clamp(py0 + dy, 0, b0.h - 1);
        int py1 = std::min(y >> 1, b1.h - 1), py1n = std::clamp(py1 + dy, 0, b1.h - 1);
        int py2 = std::min(y >> 1, b2.h - 1), py2n = std::clamp(py2 + dy, 0, b2.h - 1);
        quad_par_row_vec(brow((int16_t*)P, W, b0, py0), brow((int16_t*)P, W, b0, py0n), b0.w, w, true, bq0.data());
        quad_par_row_vec(brow((int16_t*)P, W, b1, py1), brow((int16_t*)P, W, b1, py1n), b1.w, w, false, bq1.data());
        quad_par_row_vec(brow((int16_t*)P, W, b2, py2), brow((int16_t*)P, W, b2, py2n), b2.w, w, false, bq2.data());
    }
    if (ori >= 1) {
        const BandIP& sb = bs[grp]; int sy = std::min(y, sb.h - 1);
        sm3_row_vec(brow((int16_t*)P, W, sb, std::max(0, sy - 1)), brow((int16_t*)P, W, sb, sy), brow((int16_t*)P, W, sb, std::min(sb.h - 1, sy + 1)), sb.w, bs0.data());
        for (int x = sb.w; x < w; x++) bs0[x] = bs0[sb.w - 1];
    }
    if (ori >= 2) {
        const BandIP& sb = bs[grp + 1]; int sy = std::min(y, sb.h - 1);
        sm3_row_vec(brow((int16_t*)P, W, sb, std::max(0, sy - 1)), brow((int16_t*)P, W, sb, sy), brow((int16_t*)P, W, sb, std::min(sb.h - 1, sy + 1)), sb.w, bs1.data());
        for (int x = sb.w; x < w; x++) bs1[x] = bs1[sb.w - 1];
    }
    if (use_y) {
        sm3_row_vec(brow(p[0], W, b, std::max(0, y - 1)), brow(p[0], W, b, y), brow(p[0], W, b, std::min(h - 1, y + 1)), w, bys.data());
    }

    // Power-of-2 weighted blend (zero divisions!) + fast LUT/clz class mapping
    static uint8_t act_lut[2][16][256];
    static bool lut_init = false;
    if (!lut_init) {
        for (int ho = 0; ho < 2; ho++) for (int nci = 1; nci <= 16; nci++) for (int a = 0; a < 256; a++) {
            int c = 0;
            if (a > 0) {
                int bl = 32 - __builtin_clz(uint32_t(a));
                if (!ho) c = std::min(bl, nci - 1);
                else c = std::min((bl == 1) ? 1 : (bl == 2 ? a : 2 * bl - 2 + ((a >> (bl - 2)) & 1)), nci - 1);
            }
            act_lut[ho][nci - 1][a] = uint8_t(c);
        }
        lut_init = true;
    }
    const uint8_t* alut = act_lut[g_hoct ? 1 : 0][nc - 1];
    const int16_t *q0 = bq0.data(), *q1 = bq1.data(), *q2 = bq2.data(), *s0 = bs0.data(), *s1 = bs1.data(), *ys = bys.data();

    if (!has_par) {
        for (int x = 0; x < w; x++) {
            int act = 0;
            if (ori == 1) act = use_y ? ((s0[x] + ys[x] + 1) >> 1) : s0[x];
            else if (ori == 2) act = use_y ? ((s0[x] + s1[x] + 2 * ys[x] + 2) >> 2) : ((s0[x] + s1[x] + 1) >> 1);
            else if (use_y) act = ys[x];
            kc[x] = alut[act < 255 ? act : 255];
        }
        return;
    }

    if (!use_y) {
        if (ori == 0) {
            for (int x = 0; x < w; x++) { int a = (4 * q0[x] + 2 * q1[x] + 2 * q2[x] + 4) >> 3; kc[x] = alut[a < 255 ? a : 255]; }
        } else if (ori == 1) {
            for (int x = 0; x < w; x++) { int a = (4 * q0[x] + q1[x] + q2[x] + 2 * s0[x] + 4) >> 3; kc[x] = alut[a < 255 ? a : 255]; }
        } else {
            for (int x = 0; x < w; x++) { int a = (6 * q0[x] + 2 * q1[x] + 2 * q2[x] + 3 * s0[x] + 3 * s1[x] + 8) >> 4; kc[x] = alut[a < 255 ? a : 255]; }
        }
    } else {
        if (ori == 0) {
            for (int x = 0; x < w; x++) { int a = (6 * q0[x] + 2 * q1[x] + 2 * q2[x] + 6 * ys[x] + 8) >> 4; kc[x] = alut[a < 255 ? a : 255]; }
        } else if (ori == 1) {
            for (int x = 0; x < w; x++) { int a = (6 * q0[x] + q1[x] + q2[x] + 3 * s0[x] + 5 * ys[x] + 8) >> 4; kc[x] = alut[a < 255 ? a : 255]; }
        } else {
            for (int x = 0; x < w; x++) { int a = (5 * q0[x] + q1[x] + q2[x] + 2 * s0[x] + 2 * s1[x] + 5 * ys[x] + 8) >> 4; kc[x] = alut[a < 255 ? a : 255]; }
        }
    }
}

static void enc_prectx(Out& o, int16_t* const p[3], int pi, int W, const std::vector<BandIP>& bs, size_t bi, CtxBuf& cb, std::vector<uint8_t>& t) {
    const BandIP& b = bs[bi]; const size_t n = (size_t)b.w * b.h;
    const int nc = (n < 4096) ? std::min(g_ctx, 4) : (n < 16384 ? std::min(g_ctx, 6) : g_ctx);
    cb.c.resize(nc); cb.kc.assign(b.w + 32, 0xff);
    uint16_t* ptr[16]; for (int k = 0; k < nc; k++) { if (cb.c[k].size() < n) cb.c[k].resize(n); ptr[k] = cb.c[k].data(); }
    for (int y = 0; y < b.h; y++) {
        const int16_t* r = brow(p[pi], W, b, y);
        cls_row_pre(p, pi, W, bs, bi, y, nc, cb.kc.data());
#ifdef PYR53_SIMD_WALK
        row_put_simd(cb.kc.data(), b.w, nc, ptr, r);
#else
        walk4(cb.kc.data(), b.w, nc, ptr, [&](int x, uint16_t* q) { *q = zz16(r[x]); });
#endif
    }
    for (int k = 0; k < nc; k++) { size_t m = size_t(ptr[k] - cb.c[k].data()); o.var(m); if (m) put_stream_esc(o, cb.c[k].data(), m, t); }
}

static void dec_prectx(In& in, int16_t* const p[3], int pi, int W, const std::vector<BandIP>& bs, size_t bi, CtxBuf& cb) {
    const BandIP& b = bs[bi]; const size_t n = (size_t)b.w * b.h;
    const int nc = (n < 4096) ? std::min(g_ctx, 4) : (n < 16384 ? std::min(g_ctx, 6) : g_ctx);
    cb.c.resize(nc); cb.kc.assign(b.w + 32, 0xff);
    double tf = now();
    for (int k = 0; k < nc; k++) { size_t m = in.var(); if (m > n) throw std::runtime_error("class count"); if (cb.c[k].size() < m) cb.c[k].resize(m); if (m) get_stream(in, cb.c[k].data(), m); }
    g_tf += now() - tf;
    const uint16_t* ptr[16]; for (int k = 0; k < nc; k++) ptr[k] = cb.c[k].data();
    for (int y = 0; y < b.h; y++) {
        int16_t* r = brow(p[pi], W, b, y);
        cls_row_pre(p, pi, W, bs, bi, y, nc, cb.kc.data());
#ifdef PYR53_SIMD_WALK
        row_get_simd(cb.kc.data(), b.w, nc, ptr, r);
#else
        walk4(cb.kc.data(), b.w, nc, ptr, [&](int x, const uint16_t* q) { r[x] = unzz16(*q); });
#endif
    }
}

static void enc_ctx(Out& o, const int16_t* P, int W, const std::vector<BandIP>& bs, size_t bi, CtxBuf& cb, std::vector<uint8_t>& t) {
    const BandIP& b = bs[bi]; const BandIP* pb = bi >= 4 ? &bs[bi - 3] : nullptr; const size_t n = (size_t)b.w * b.h; cb.c.resize(g_ctx); cb.kc.assign(b.w + 32, 0xff);
    uint16_t* ptr[16]; for (int k = 0; k < g_ctx; k++) { if (cb.c[k].size() < n) cb.c[k].resize(n); ptr[k] = cb.c[k].data(); }
    for (int y = 0; y < b.h; y++) { const int16_t* r = brow((int16_t*)P, W, b, y);
        cls_row(y ? brow((int16_t*)P, W, b, y - 1) : nullptr, pb ? brow((int16_t*)P, W, *pb, std::min(y >> 1, pb->h - 1)) : nullptr, b.w, pb ? pb->w : 0, cb.kc.data());
#ifdef PYR53_SIMD_WALK
        row_put_simd(cb.kc.data(), b.w, g_ctx, ptr, r); }
#else
        walk4(cb.kc.data(), b.w, g_ctx, ptr, [&](int x, uint16_t* q) { *q = zz16(r[x]); }); }
#endif
    for (int k = 0; k < g_ctx; k++) { size_t m = size_t(ptr[k] - cb.c[k].data()); o.var(m); if (m) put_stream_esc(o, cb.c[k].data(), m, t); }
}
static void dec_ctx(In& in, int16_t* P, int W, const std::vector<BandIP>& bs, size_t bi, CtxBuf& cb) {
    const BandIP& b = bs[bi]; const BandIP* pb = bi >= 4 ? &bs[bi - 3] : nullptr; cb.c.resize(g_ctx); cb.kc.assign(b.w + 32, 0xff);
    double tf = now();
    for (int k = 0; k < g_ctx; k++) { size_t n = in.var(); if (n > (size_t)b.w * b.h) throw std::runtime_error("class count"); if (cb.c[k].size() < n) cb.c[k].resize(n); if (n) get_stream(in, cb.c[k].data(), n); }
    g_tf += now() - tf; const uint16_t* ptr[16]; for (int k = 0; k < g_ctx; k++) ptr[k] = cb.c[k].data();
    for (int y = 0; y < b.h; y++) { int16_t* r = brow(P, W, b, y);
        cls_row(y ? brow(P, W, b, y - 1) : nullptr, pb ? brow(P, W, *pb, std::min(y >> 1, pb->h - 1)) : nullptr, b.w, pb ? pb->w : 0, cb.kc.data());
#ifdef PYR53_SIMD_WALK
        row_get_simd(cb.kc.data(), b.w, g_ctx, ptr, r); }
#else
        walk4(cb.kc.data(), b.w, g_ctx, ptr, [&](int x, const uint16_t* q) { r[x] = unzz16(*q); }); }
#endif
}
// ---- coding of three transformed planes (row stride = W) into / out of a byte stream; no allocation inside
static void enc_planes(int16_t* const p[3], int W, int H, Out& o, std::vector<uint16_t>& s, std::vector<uint8_t>& t) {
    Ctx c = levels(W, H); auto bs = bands_ip(c); if (s.size() < (size_t)W * H) s.resize((size_t)W * H);
    const bool joint = g_ctx > 0 && !g_prectx && g_ctxsw && g_ctxj;
    for (size_t pi = 0; pi < 3; pi++) { int16_t* P = p[pi]; size_t k = 0; for (size_t bi = 0; bi < bs.size(); bi++) { const BandIP& b = bs[bi]; const bool mg = merged(bs, bi);
        if (!mg || (bi - 1) % 3 == 0) k = 0;
        g_sp = int(pi); g_sl = bi == 0 ? c.L : b.l + 1; g_sb = bi == 0 ? 0 : int((bi - 1) % 3) + 1;
        if (bi == 0) { for (int y = 0; y < b.h; y++) { const int16_t* r = brow(P, W, b, y); uint16_t* d = s.data() + k; k += b.w;
                if (!y) { d[0] = zz16(r[0]); for (int x = 1; x < b.w; x++) d[x] = zz16(int16_t(r[x] - r[x - 1])); continue; }
                const int16_t* u = brow(P, W, b, y - 1); d[0] = zz16(int16_t(r[0] - u[0]));
                for (int x = 1; x < b.w; x++) d[x] = zz16(int16_t(r[x] - medf(r[x - 1], u[x], u[x - 1]))); } }
        else if (rice_band(b, bi)) { thread_local std::vector<uint8_t> kc; enc_rice(o, P, W, bs, bi, kc, t); continue; }
        else if (joint) continue;                                        // detail bands: jointly below
        else if (ctx_band(bi) && g_prectx) { thread_local CtxBuf cb; enc_prectx(o, p, int(pi), W, bs, bi, cb, t); continue; }
        else if (ctx_band(bi) && g_ctxsw) { enc_ctxsw(o, P, W, bs, bi, t); continue; }
        else if (ctx_band(bi)) { thread_local CtxBuf cb; enc_ctx(o, P, W, bs, bi, cb, t); continue; }
        else for (int y = 0; y < b.h; y++) { const int16_t* r = brow(P, W, b, y); uint16_t* d = s.data() + k; for (int x = 0; x < b.w; x++) d[x] = zz16(r[x]); k += b.w; }
        if (!mg || (bi - 1) % 3 == 2) put_stream_esc(o, s.data(), k, t); } }
    if (joint) for (size_t bi = 1; bi < bs.size(); bi++) if (!rice_band(bs[bi], bi)) enc_ctxj(o, p, W, bs, bi, t);
}
static void dec_planes(In& in, int16_t* const p[3], int W, int H, std::vector<uint16_t>& s) {
    Ctx c = levels(W, H); auto bs = bands_ip(c); if (s.size() < (size_t)W * H) s.resize((size_t)W * H);
    const bool joint = g_ctx > 0 && !g_prectx && g_ctxsw && g_ctxj;
    for (int pi = 0; pi < 3; pi++) { int16_t* P = p[pi]; size_t k = 0; for (size_t bi = 0; bi < bs.size(); bi++) { const BandIP& b = bs[bi]; size_t n = (size_t)b.w * b.h; const bool mg = merged(bs, bi);
        if (joint && bi > 0 && !rice_band(b, bi)) continue;
        if (rice_band(b, bi)) { thread_local std::vector<uint8_t> kc; double tf = now(); dec_rice(in, P, W, bs, bi, kc); g_tf += now() - tf; continue; }
        if (ctx_band(bi) && g_prectx) { thread_local CtxBuf cb; dec_prectx(in, p, pi, W, bs, bi, cb); continue; }
        if (ctx_band(bi) && g_ctxsw) { dec_ctxsw(in, P, W, bs, bi); continue; }
        if (ctx_band(bi)) { thread_local CtxBuf cb; dec_ctx(in, P, W, bs, bi, cb); continue; }
        if (!mg || (bi - 1) % 3 == 0) { if (mg) n += (size_t)bs[bi + 1].w * bs[bi + 1].h + (size_t)bs[bi + 2].w * bs[bi + 2].h;
            double tf = now(); get_stream(in, s.data(), n); g_tf += now() - tf; k = 0; }
        if (bi == 0) { for (int y = 0; y < b.h; y++) { int16_t* r = brow(P, W, b, y); const uint16_t* d = s.data() + k; k += b.w;
                if (!y) { int v = unzz16(d[0]); r[0] = int16_t(v); for (int x = 1; x < b.w; x++) r[x] = int16_t(v += unzz16(d[x])); continue; }
                const int16_t* u = brow(P, W, b, y - 1); int a = r[0] = int16_t(u[0] + unzz16(d[0]));
                for (int x = 1; x < b.w; x++) r[x] = int16_t(a = medf(a, u[x], u[x - 1]) + unzz16(d[x])); } }
        else for (int y = 0; y < b.h; y++) { int16_t* r = brow(P, W, b, y); const uint16_t* d = s.data() + k; for (int x = 0; x < b.w; x++) r[x] = unzz16(d[x]); k += b.w; } } }
    if (joint) for (size_t bi = 1; bi < bs.size(); bi++) if (!rice_band(bs[bi], bi)) dec_ctxj(in, p, W, bs, bi);
}
static std::vector<uint8_t> enc_ip(const uint8_t* rgb, int W, int H, double& txf, double& tent) {
    Ctx c = levels(W, H); size_t N = (size_t)W * H; std::vector<std::vector<int16_t>> p(3, std::vector<int16_t>(N)); xf16::Work wk;
    double t0 = now(); xf16::rct(rgb, N, p[0].data(), p[1].data(), p[2].data());
    for (auto& P : p) for (int l = 0; l < c.L; l++) xf16::fwd2_ip(P.data(), (size_t)W << l, c.lw[l], c.lh[l], wk);
    txf = now() - t0; t0 = now();
    if (const char* fn = getenv("XDUMP")) { FILE* f = fopen(fn, "wb"); int32_t hd[2] = {W, H}; fwrite(hd, 4, 2, f); for (auto& P : p) fwrite(P.data(), 2, N, f); fclose(f); }   // transformed planes, in-place layout
    Out o; o.raw(&W, 4); o.raw(&H, 4); std::vector<uint16_t> s(N); std::vector<uint8_t> t; int16_t* const pp[3] = {p[0].data(), p[1].data(), p[2].data()};
    enc_planes(pp, W, H, o, s, t);
    tent = now() - t0; return o.b;
}
static std::vector<uint8_t> dec_ip(const std::vector<uint8_t>& buf, double& txf, double& tent) {
    In in{buf.data(), buf.data() + buf.size()}; int W, H; memcpy(&W, in.take(4), 4); memcpy(&H, in.take(4), 4);
    Ctx c = levels(W, H); size_t N = (size_t)W * H; std::vector<std::vector<int16_t>> p(3, std::vector<int16_t>(N)); xf16::Work wk;
    double t0 = now(); std::vector<uint16_t> s(N); g_tf = 0; int16_t* const pp[3] = {p[0].data(), p[1].data(), p[2].data()};
    dec_planes(in, pp, W, H, s);
    tent = now() - t0; t0 = now();
    for (auto& P : p) for (int l = c.L - 1; l >= 0; l--) xf16::inv2_ip(P.data(), (size_t)W << l, c.lw[l], c.lh[l], wk);
    std::vector<uint8_t> rgb(N * 3); xf16::irct(p[0].data(), p[1].data(), p[2].data(), N, rgb.data());
    txf = now() - t0; return rgb;
}
#ifndef PYR53X_NO_MAIN
int main(int argc, char** argv) {
    double tr = 0, to = 0;
    for (int a = 1; a < argc; a++) {
        FILE* fp = fopen(argv[a], "rb"); int W, H, mx; if (!fp || fscanf(fp, "P6 %d %d %d", &W, &H, &mx) != 3) continue; fgetc(fp);
        std::vector<uint8_t> rgb((size_t)W * H * 3); if (fread(rgb.data(), 1, rgb.size(), fp) != rgb.size()) return 1; fclose(fp);
        double exf = 1e9, een = 1e9, dxf = 1e9, den = 1e9, tf = 1e9; std::vector<uint8_t> b, d;
        for (int r = 0; r < 5; r++) { double a1, a2, a3, a4; b = enc_ip(rgb.data(), W, H, a1, a2); d = dec_ip(b, a3, a4);
            exf = std::min(exf, a1); een = std::min(een, a2); dxf = std::min(dxf, a3); den = std::min(den, a4); tf = std::min(tf, g_tf); }
        double mp = (double)W * H / 1e6;
        printf("%-24s %dx%d %9zu bytes %.3f bpp ok=%d | enc xf %.1f + ent %.1f ms = %.0f MP/s | dec ent %.1f (fse4 %.1f) + xf %.1f ms = %.0f MP/s\n", strrchr(argv[a], '/') ? strrchr(argv[a], '/') + 1 : argv[a], W, H, b.size(), 8.0 * b.size() / (W * H), d == rgb,
            exf * 1e3, een * 1e3, mp / (exf + een), den * 1e3, tf * 1e3, dxf * 1e3, mp / (den + dxf));
        tr += W * H * 3; to += b.size();
    }
    if (argc > 2) printf("TOTAL %.0f -> %.0f bytes, %.3f bpp\n", tr, to, 8 * to / (tr / 3));
}
#endif

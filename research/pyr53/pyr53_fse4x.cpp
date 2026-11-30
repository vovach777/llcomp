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
// Default preset (no entropy-mode flag in the environment): QUADCTX=1 CTX=8 CTXTL=10 (Argon's base, 29.11).
// Any of the flags below switches the preset off, so every older command line gives the same bytes as before
// (CTX=0 for the plain one-table-per-band line).
static bool preset_on() { for (const char* e : {"CTX", "QUADCTX", "PRECTX", "FASTCTX", "FASTRICE", "RICE", "CTXJ", "CTXP", "MERGEN"}) if (getenv(e)) return false; return true; }
static const bool g_preset = preset_on();
static inline unsigned ctx_tl_default() { return g_preset ? 10u : 12u; }
static int g_ctx = getenv("CTX") ? std::min(16, atoi(getenv("CTX"))) : g_preset ? 8 : 0, g_ctxp = getenv("CTXP") ? atoi(getenv("CTXP")) : 0;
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
static bool build_dtable_unzz(const short* norm, unsigned mx, unsigned tl, uint32_t* T) {
    thread_local std::vector<uint16_t> nxt(1024);
    const uint32_t ts = 1u << tl, mask = ts - 1, step = (ts >> 1) + (ts >> 3) + 3; uint32_t hi = ts - 1;
    for (unsigned s = 0; s <= mx; ++s) { if (norm[s] == -1) { T[hi--] = s; nxt[s] = 1; } else nxt[s] = uint16_t(norm[s]); }
    uint32_t pos = 0;
    for (unsigned s = 0; s <= mx; ++s) for (int k = 0; k < norm[s]; ++k) { T[pos] = s; pos = (pos + step) & mask; while (pos > hi) pos = (pos + step) & mask; }
    if (pos) return false;
    for (uint32_t u = 0; u < ts; ++u) {
        uint32_t s = T[u], ns = nxt[s]++, nb = tl - bwv(ns) + 1;
        uint32_t uz = uint32_t(int32_t(unzz16(uint16_t(s)))) << 20;
        T[u] = (((ns << nb) - ts) & 0xffffu) | (nb << 16) | uz;
    }
    return true;
}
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
    unsigned present = 0, tl = 5; static const unsigned ctl = getenv("CTXTL") ? atoi(getenv("CTXTL")) : ctx_tl_default();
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
static void dec_ctxsw_init_unzz(In& in, CtxDec& d, int nc) {
    if (in.u8() != 8) throw std::runtime_error("ctx mode"); size_t len = in.var(); const uint8_t* src = in.take(len); size_t h = 0;
    if (len < 3) throw std::runtime_error("ctx header"); unsigned tl = src[h++]; unsigned present = src[h] | src[h + 1] << 8; h += 2;
    if (tl < 5 || tl > 13) throw std::runtime_error("ctx tl"); d.tab.resize((size_t)nc << tl); d.tl = tl;
    for (int k = 0; k < nc; k++) { d.T[k] = nullptr; if (!(present >> k & 1)) continue; short norm[1024]; unsigned mx = 1023, tk;
        size_t hh = FSE_readNCount(norm, &mx, &tk, src + h, len - h); if (FSE_isError(hh) || tk != tl) throw std::runtime_error("ctx ncount"); h += hh;
        uint32_t* T = &d.tab[(size_t)k << tl]; if (!build_dtable_unzz(norm, mx, tl, T)) throw std::runtime_error("ctx spread"); d.T[k] = T; }
    if (FSE_isError(BIT_initDStream(&d.bd, src + h, len - h))) throw std::runtime_error("ctx bitstream");
    for (int k = 0; k < 4; ++k) { d.st[k] = uint32_t(BIT_readBits(&d.bd, tl)); BIT_reloadDStream(&d.bd); }
    d.i = 0;
}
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
    static const unsigned ctl = getenv("CTXTL") ? atoi(getenv("CTXTL")) : ctx_tl_default(); const unsigned tcap = std::min(ctl, std::max(9u, bwv(uint32_t(n)) - 1 - 4));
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
// ---- PRECTX=1|2 (Argon, 2026-11-28): the class of a detail coefficient uses only bands decoded before its band, so
// a whole row's classes are known before the row is decoded and no row depends on the one above.
//   q0 = own parent, q1, q2 = parents of the other two orientations, each interpolated inside the 2x2 quad toward the
//        child's side (nearest parent neighbour by the child's parity, horizontally and vertically);
//   s0, s1 = same-level siblings already decoded (HL before LH before HH), 3x3 cross-smoothed;
//   ys = (PRECTX=2, U and V only) |Y| of the same band, 3x3 cross-smoothed (Y is decoded before U and V).
// Activity = power-of-two blend; class = half octaves 0,1,2,3,4-5,6-7,8-11,12-15,16-23,24-31,... capped at nc - 1,
// nc = CTX on bands >= 16K coefficients, min(CTX, 6) >= 4K, min(CTX, 4) below.
// Coded with the table switch inside FSE4 (one stream per band, CTXSW=1, default) or as class streams (CTXSW=0,
// Argon's prototype layout).
static int g_prectx = getenv("PRECTX") ? atoi(getenv("PRECTX")) : 0;
static int g_fastctx = getenv("FASTCTX") ? atoi(getenv("FASTCTX")) : 0;
static int g_fastrice = getenv("FASTRICE") ? atoi(getenv("FASTRICE")) : 0;
static int g_frlev = getenv("FRLEV") ? atoi(getenv("FRLEV")) : 1;
static int g_quadctx = getenv("QUADCTX") ? atoi(getenv("QUADCTX")) : g_preset ? 1 : 0;


// Precomputed parent activity cache per (plane, level):
// For each parent level pg = grp - 3, computes 3 compact int16_t maps of size (ph * pw):
//   Pmap[ori][py*pw + px] = (4*|P_ori| + 2*|P_o1| + 2*|P_o2| + 4) >> 3  (or smoothed 3x3 when mode==12)
// Computed ONCE per level (1/4 of child pixels -> amortized < 0.5 vec ops/child)!
struct ParCache {
    int W = 0, H = 0, pi = -1;
    size_t pg = 0;
    int pw = 0, ph = 0, mode = 0;
    std::vector<int16_t> m[3]; // 3 orientation-specific parent maps
    std::vector<int16_t> m_up[3]; // optional pre-interpolated or smoothed

    void ensure(const int16_t* P, int W_, int H_, int pi_, const std::vector<BandIP>& bs, size_t pg_, int mode_) {
        if (W == W_ && H == H_ && pi == pi_ && pg == pg_ && mode == mode_) return;
        W = W_; H = H_; pi = pi_; pg = pg_; mode = mode_;
        const BandIP& b0 = bs[pg]; const BandIP& b1 = bs[pg + 1]; const BandIP& b2 = bs[pg + 2];
        pw = std::max({b0.w, b1.w, b2.w});
        ph = std::max({b0.h, b1.h, b2.h});
        const size_t sz = size_t(ph) * pw;
        for (int k = 0; k < 3; k++) m[k].resize(sz + 32);

        const bool own_only = (mode == 1);
        for (int y = 0; y < ph; y++) {
            const int16_t* r0 = brow((int16_t*)P, W, b0, std::min(y, b0.h - 1));
            const int16_t* r1 = brow((int16_t*)P, W, b1, std::min(y, b1.h - 1));
            const int16_t* r2 = brow((int16_t*)P, W, b2, std::min(y, b2.h - 1));
            int16_t* d0 = m[0].data() + size_t(y) * pw;
            int16_t* d1 = m[1].data() + size_t(y) * pw;
            int16_t* d2 = m[2].data() + size_t(y) * pw;
            int x = 0;
            const int minw = std::min({b0.w, b1.w, b2.w});
#if defined(__AVX2__) && !defined(PYR53_FASTCTX_SCALAR)
            const __m256i cap = _mm256_set1_epi16(2047), k2 = _mm256_set1_epi16(2);
            for (; x + 16 <= minw; x += 16) {
                const __m256i a0 = _mm256_min_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(r0 + x))), cap);
                const __m256i a1 = _mm256_min_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(r1 + x))), cap);
                const __m256i a2 = _mm256_min_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(r2 + x))), cap);
                if (own_only) {
                    _mm256_storeu_si256((__m256i*)(d0 + x), a0);
                    _mm256_storeu_si256((__m256i*)(d1 + x), a1);
                    _mm256_storeu_si256((__m256i*)(d2 + x), a2);
                } else {
                    const __m256i s = _mm256_add_epi16(_mm256_add_epi16(a0, a1), _mm256_add_epi16(a2, k2));
                    _mm256_storeu_si256((__m256i*)(d0 + x), _mm256_srli_epi16(_mm256_add_epi16(s, a0), 2)); // (2a0+a1+a2+2)>>2
                    _mm256_storeu_si256((__m256i*)(d1 + x), _mm256_srli_epi16(_mm256_add_epi16(s, a1), 2));
                    _mm256_storeu_si256((__m256i*)(d2 + x), _mm256_srli_epi16(_mm256_add_epi16(s, a2), 2));
                }
            }
#endif
            for (; x < pw; x++) {
                const int a0 = std::min(iabs16(r0[std::min(x, b0.w - 1)]), 2047);
                const int a1 = std::min(iabs16(r1[std::min(x, b1.w - 1)]), 2047);
                const int a2 = std::min(iabs16(r2[std::min(x, b2.w - 1)]), 2047);
                if (own_only) { d0[x] = int16_t(a0); d1[x] = int16_t(a1); d2[x] = int16_t(a2); }
                else {
                    const int s = a0 + a1 + a2 + 2;
                    d0[x] = int16_t((s + a0) >> 2);
                    d1[x] = int16_t((s + a1) >> 2);
                    d2[x] = int16_t((s + a2) >> 2);
                }
            }
        }
        if (mode == 12) {
            // One-time 3x3 cross smoothing on parent maps (1/4 pixels -> < 0.4 vec ops/child!)
            for (int k = 0; k < 3; k++) {
                m_up[k].resize(sz + 32);
                for (int y = 0; y < ph; y++) {
                    const int16_t* u = m[k].data() + size_t(std::max(0, y - 1)) * pw;
                    const int16_t* c = m[k].data() + size_t(y) * pw;
                    const int16_t* d = m[k].data() + size_t(std::min(ph - 1, y + 1)) * pw;
                    int16_t* o = m_up[k].data() + size_t(y) * pw;
                    o[0] = int16_t((5 * c[0] + u[0] + d[0] + c[pw > 1 ? 1 : 0] + 4) >> 3);
                    int x = 1;
#if defined(__AVX2__) && !defined(PYR53_FASTCTX_SCALAR)
                    const __m256i k4 = _mm256_set1_epi16(4);
                    for (; x + 16 < pw; x += 16) {
                        const __m256i vc = _mm256_loadu_si256((const __m256i*)(c + x));
                        const __m256i vl = _mm256_loadu_si256((const __m256i*)(c + x - 1));
                        const __m256i vr = _mm256_loadu_si256((const __m256i*)(c + x + 1));
                        const __m256i vu = _mm256_loadu_si256((const __m256i*)(u + x));
                        const __m256i vd = _mm256_loadu_si256((const __m256i*)(d + x));
                        __m256i s = _mm256_add_epi16(_mm256_slli_epi16(vc, 2), _mm256_add_epi16(_mm256_add_epi16(vl, vr), _mm256_add_epi16(vu, vd)));
                        _mm256_storeu_si256((__m256i*)(o + x), _mm256_srli_epi16(_mm256_add_epi16(s, k4), 3));
                    }
#endif
                    for (; x < pw; x++) o[x] = int16_t((4 * c[x] + u[x] + d[x] + c[x - 1] + c[std::min(pw - 1, x + 1)] + 4) >> 3);
                }
                m[k].swap(m_up[k]);
            }
        }
    }
};
static thread_local ParCache g_pc;


// Fast half-octave class mapping for 16 int16 activities in AVX2 (bit-exact match with kPreT[0..nt-1]!)
// Note: kPreT[15] = {1,2,3,4,6,8,12,16,24,32,48,64,96,128,192}
#if defined(__AVX2__) && !defined(PYR53_FASTCTX_SCALAR)
static inline __m128i act16_to_cls_avx2(__m256i a, int nt) {
    // IEEE-754 float half-octave trick: for a in 1..2047, float(a) has exponent e = 127 + floor(log2(a))
    // and top mantissa bit m = (a >> (b-2)) & 1 at bit 22!
    // So ((bits >> 22) - 252) gives: a=1->2, a=2->4, a=3->5, a=4..5->6, a=6..7->7, a=8..11->8, ...
    // Let's compare directly with kPreT using fast unrolled cmpgt when nt <= 9, or float trick!
    // Wait: float trick is only 6 ops vs 9 cmpgt+sub (18 ops)! Let's verify exactness:
    // a=0 -> 0; a=1 -> 1; a=2 -> 2; a=3 -> 3; a=4..5 -> 4; a=6..7 -> 5; a=8..11 -> 6; a=12..15 -> 7; a=16..23 -> 8; a>=24 -> 9!
    // For a >= 2: (float_bits >> 22) - 254:
    //   a=2: exp=128, m=0 -> (128*2+0)-254 = 2
    //   a=3: exp=128, m=1 -> (128*2+1)-254 = 3
    //   a=4..5: exp=129, m=0 -> 4
    //   a=6..7: exp=129, m=1 -> 5
    //   a=8..11: exp=130, m=0 -> 6
    //   a=12..15: exp=130, m=1 -> 7
    //   a=16..23: exp=131, m=0 -> 8
    //   a=24..31: exp=131, m=1 -> 9
    // And for a=1: exp=127, m=0 -> 254-254 = 0, so max(a_clamped_1, (bits>>22)-254) gives a=0->0, a=1->1, a>=2->exact!!
    const __m256i lo32 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a));
    const __m256i hi32 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a, 1));
    const __m256i k254 = _mm256_set1_epi32(254), k1 = _mm256_set1_epi32(1), knt = _mm256_set1_epi32(nt);
    const __m256i flo = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(lo32)), 22), k254);
    const __m256i fhi = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(hi32)), 22), k254);
    const __m256i clo = _mm256_min_epi32(_mm256_max_epi32(_mm256_min_epi32(lo32, k1), flo), knt);
    const __m256i chi = _mm256_min_epi32(_mm256_max_epi32(_mm256_min_epi32(hi32, k1), fhi), knt);
    const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(clo, chi), 0xD8);
    const __m256i p8  = _mm256_permute4x64_epi64(_mm256_packus_epi16(p16, p16), 0x08);
    return _mm256_castsi256_si128(p8);
}
#endif

static inline uint8_t act1_to_cls(int a, int nt) {
    if (a <= 1) return uint8_t(a > 0 ? std::min(1, nt) : 0);
    const int b = 32 - __builtin_clz(uint32_t(a));
    const int c = (b == 2) ? a : (2 * b - 2 + ((a >> (b - 2)) & 1));
    return uint8_t(std::min(c, nt));
}

static void cls_row_fast(int16_t* const p[3], int pi, int W, int H, const std::vector<BandIP>& bs, size_t bi, int y, int nc, uint8_t* kc, ParCache& pc) {
    const BandIP& b = bs[bi]; const int w = b.w; const int ori = int((bi - 1) % 3); const size_t grp = bi - size_t(ori);
    const bool has_par = (grp >= 4);
    const int nt = nc - 1;
    const int m = g_fastctx;
    const int16_t* P = p[pi];

    const bool use_interp = (m == 3 || m == 5 || m == 6 || m == 8 || m == 10 || m == 11 || m == 13);
    const bool use_sib    = (m >= 4 && m != 9 && m != 13) && (ori >= 1);
    const bool use_sib1d  = (m == 6) && (ori >= 1);
    const bool use_up     = (m == 7 || m == 8 || m == 9 || m == 10 || m == 12 || m == 13) && (y > 0);
    const bool use_y      = (m == 10 || m == 11) && (pi > 0);

    const int16_t *pmc = nullptr, *pmv = nullptr;
    int pw = 0;
    if (has_par) {
        pc.ensure(P, W, H, pi, bs, grp - 3, m);
        pw = pc.pw;
        const int py = std::min(y >> 1, pc.ph - 1);
        const int pyn = std::clamp(py + ((y & 1) ? 1 : -1), 0, pc.ph - 1);
        pmc = pc.m[ori].data() + size_t(py) * pw;
        pmv = pc.m[ori].data() + size_t(pyn) * pw;
    }
    const int16_t* s0 = (use_sib && ori >= 1) ? brow((int16_t*)P, W, bs[grp], std::min(y, bs[grp].h - 1)) : nullptr;
    const int16_t* s1 = (use_sib && ori >= 2) ? brow((int16_t*)P, W, bs[grp + 1], std::min(y, bs[grp + 1].h - 1)) : nullptr;
    const int sw0 = (use_sib && ori >= 1) ? bs[grp].w : 0;
    const int sw1 = (use_sib && ori >= 2) ? bs[grp + 1].w : 0;
    const int16_t* up = use_up ? brow((int16_t*)P, W, b, y - 1) : nullptr;
    const int16_t* yr = use_y  ? brow(p[0], W, b, y) : nullptr;

    auto eval_scalar = [&](int x) -> uint8_t {
        int pv = 0;
        if (has_par) {
            const int px = std::min(x >> 1, pw - 1);
            if (use_interp) {
                const int pxn = std::clamp(px + ((x & 1) ? 1 : -1), 0, pw - 1);
                pv = (2 * pmc[px] + pmc[pxn] + pmv[px] + 2) >> 2;
            } else pv = pmc[px];
        }
        int sv = 0;
        if (s0) {
            int xc = std::min(x, sw0 - 1);
            if (use_sib1d) sv += (2 * std::min(iabs16(s0[xc]), 2047) + std::min(iabs16(s0[std::max(0, xc - 1)]), 2047) + std::min(iabs16(s0[std::min(sw0 - 1, xc + 1)]), 2047) + 2) >> 2;
            else sv += std::min(iabs16(s0[xc]), 2047);
        }
        if (s1) {
            int xc = std::min(x, sw1 - 1);
            if (use_sib1d) sv = (sv + ((2 * std::min(iabs16(s1[xc]), 2047) + std::min(iabs16(s1[std::max(0, xc - 1)]), 2047) + std::min(iabs16(s1[std::min(sw1 - 1, xc + 1)]), 2047) + 2) >> 2) + 1) >> 1;
            else sv = (sv + std::min(iabs16(s1[xc]), 2047) + 1) >> 1;
        }
        int uv = 0;
        if (up) {
            const int xl = x > 0 ? x - 1 : 0, xr = x + 1 < w ? x + 1 : w - 1;
            uv = (2 * std::min(iabs16(up[x]), 2047) + std::min(iabs16(up[xl]), 2047) + std::min(iabs16(up[xr]), 2047) + 2) >> 2;
        }
        int yv = use_y ? std::min(iabs16(yr[x]), 2047) : 0;

        // Clean power-of-2 blend
        int a = 0;
        if (!has_par) {
            a = use_up ? (use_sib ? ((uv + sv + 1) >> 1) : uv) : (use_sib ? sv : yv);
        } else if (!use_up && !use_y) {
            a = use_sib ? ((5 * pv + 3 * sv + 4) >> 3) : pv;
        } else if (use_up && !use_y) {
            a = use_sib ? ((4 * pv + 2 * sv + 2 * uv + 4) >> 3) : ((5 * pv + 3 * uv + 4) >> 3);
        } else if (!use_up && use_y) {
            a = use_sib ? ((4 * pv + 2 * sv + 2 * yv + 4) >> 3) : ((5 * pv + 3 * yv + 4) >> 3);
        } else {
            a = use_sib ? ((3 * pv + 2 * sv + 2 * uv + yv + 4) >> 3) : ((4 * pv + 2 * uv + 2 * yv + 4) >> 3);
        }
        return act1_to_cls(a, nt);
    };

    int x = 0;
#if defined(__AVX2__) && !defined(PYR53_FASTCTX_SCALAR)
    if (has_par) {
        int lim = w - 16;
        if (use_up) lim = std::min(lim, w - 17);
        if (s0) lim = std::min(lim, use_sib1d ? sw0 - 17 : sw0 - 16);
        if (s1) lim = std::min(lim, use_sib1d ? sw1 - 17 : sw1 - 16);
        const int plim = use_interp ? (pw - 9) : (pw - 8);
        for (; x < 2 && x < w; x++) kc[x] = eval_scalar(x);
        const __m256i cap = _mm256_set1_epi16(2047), k2 = _mm256_set1_epi16(2), k4 = _mm256_set1_epi16(4);
        const __m128i k2_128 = _mm_set1_epi16(2);
        for (; x <= lim && (x >> 1) <= plim; x += 16) {
            const int px = x >> 1;
            __m256i pv;
            if (use_interp) {
                const __m128i vc = _mm_loadu_si128((const __m128i*)(pmc + px));
                const __m128i vl = _mm_loadu_si128((const __m128i*)(pmc + px - 1));
                const __m128i vr = _mm_loadu_si128((const __m128i*)(pmc + px + 1));
                const __m128i vv = _mm_loadu_si128((const __m128i*)(pmv + px));
                const __m128i base = _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(vc, 1), vv), k2_128);
                const __m128i ev = _mm_srli_epi16(_mm_add_epi16(base, vl), 2);
                const __m128i od = _mm_srli_epi16(_mm_add_epi16(base, vr), 2);
                pv = _mm256_set_m128i(_mm_unpackhi_epi16(ev, od), _mm_unpacklo_epi16(ev, od));
            } else {
                const __m128i vc = _mm_loadu_si128((const __m128i*)(pmc + px));
                pv = _mm256_set_m128i(_mm_unpackhi_epi16(vc, vc), _mm_unpacklo_epi16(vc, vc));
            }
            __m256i sv = _mm256_setzero_si256();
            if (s0) {
                if (use_sib1d) {
                    const __m256i c = _mm256_min_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(s0 + x))), cap);
                    const __m256i l = _mm256_min_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(s0 + x - 1))), cap);
                    const __m256i r = _mm256_min_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(s0 + x + 1))), cap);
                    sv = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(c, 1), _mm256_add_epi16(l, r)), k2), 2);
                } else {
                    sv = _mm256_min_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(s0 + x))), cap);
                }
            }
            if (s1) {
                __m256i t1;
                if (use_sib1d) {
                    const __m256i c = _mm256_min_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(s1 + x))), cap);
                    const __m256i l = _mm256_min_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(s1 + x - 1))), cap);
                    const __m256i r = _mm256_min_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(s1 + x + 1))), cap);
                    t1 = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(c, 1), _mm256_add_epi16(l, r)), k2), 2);
                } else {
                    t1 = _mm256_min_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(s1 + x))), cap);
                }
                sv = _mm256_avg_epu16(sv, t1);
            }
            __m256i uv = _mm256_setzero_si256();
            if (use_up) {
                const __m256i c = _mm256_min_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(up + x))), cap);
                const __m256i l = _mm256_min_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(up + x - 1))), cap);
                const __m256i r = _mm256_min_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(up + x + 1))), cap);
                uv = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(c, 1), _mm256_add_epi16(l, r)), k2), 2);
            }
            __m256i yv = use_y ? _mm256_min_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)(yr + x))), cap) : _mm256_setzero_si256();

            __m256i a;
            if (!use_up && !use_y) {
                if (use_sib) {
                    const __m256i p5 = _mm256_add_epi16(_mm256_slli_epi16(pv, 2), pv);
                    const __m256i s3 = _mm256_add_epi16(_mm256_slli_epi16(sv, 1), sv);
                    a = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(p5, s3), k4), 3);
                } else a = pv;
            } else if (use_up && !use_y) {
                if (use_sib) {
                    a = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(pv, 2), _mm256_slli_epi16(_mm256_add_epi16(sv, uv), 1)), k4), 3);
                } else {
                    const __m256i p5 = _mm256_add_epi16(_mm256_slli_epi16(pv, 2), pv);
                    const __m256i u3 = _mm256_add_epi16(_mm256_slli_epi16(uv, 1), uv);
                    a = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(p5, u3), k4), 3);
                }
            } else if (!use_up && use_y) {
                if (use_sib) {
                    a = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(pv, 2), _mm256_slli_epi16(_mm256_add_epi16(sv, yv), 1)), k4), 3);
                } else {
                    const __m256i p5 = _mm256_add_epi16(_mm256_slli_epi16(pv, 2), pv);
                    const __m256i y3 = _mm256_add_epi16(_mm256_slli_epi16(yv, 1), yv);
                    a = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(p5, y3), k4), 3);
                }
            } else {
                if (use_sib) {
                    const __m256i p3 = _mm256_add_epi16(_mm256_slli_epi16(pv, 1), pv);
                    a = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(p3, _mm256_slli_epi16(_mm256_add_epi16(sv, uv), 1)), _mm256_add_epi16(yv, k4)), 3);
                } else {
                    a = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(pv, 2), _mm256_slli_epi16(_mm256_add_epi16(uv, yv), 1)), k4), 3);
                }
            }
            _mm_storeu_si128((__m128i*)(kc + x), act16_to_cls_avx2(a, nt));
        }
    }
#endif
    for (; x < w; x++) kc[x] = eval_scalar(x);
}

static inline int prectx_nc(size_t n) { return n < 4096 ? std::min(g_ctx, 4) : n < 16384 ? std::min(g_ctx, 6) : g_ctx; }
// One pass per row. All inputs are |coefficient| clamped to 4095 (A4) so every sum fits int16; q / s / ys are then
// clamped to 2047 before the blend (fixed-weight sums of 16 stay below 32768). Edges and narrow bands go through the
// scalar element function, the interior through AVX2 (16 children per step); both compute the same integers.
struct PreRow { const int16_t *pc[3], *pv[3]; int pw[3]; const int16_t *su[2], *sc[2], *sd[2]; int sw[2]; const int16_t *yu, *yc, *yd; int ori, nsib; bool par, usey; };
static inline int A4(int16_t v) { return std::min(v < 0 ? -int(v) : int(v), 4095); }
static inline int qpar(const PreRow& r, int k, int x) {   // child-aware quad parent, own (k == 0) or other orientation
    const int pw = r.pw[k], px = std::min(x >> 1, pw - 1), pxn = std::clamp(px + ((x & 1) ? 1 : -1), 0, pw - 1);
    const int c = A4(r.pc[k][px]), h = A4(r.pc[k][pxn]), v = A4(r.pv[k][px]);
    return std::min(k == 0 ? (4 * c + 2 * h + 2 * v + 4) >> 3 : (2 * c + h + v + 2) >> 2, 2047);
}
static inline int sm3e(const int16_t* u, const int16_t* c, const int16_t* d, int sw, int x) {   // 3x3 cross, edge = last column
    if (x >= sw) x = sw - 1;
    if (x == 0) return std::min((5 * A4(c[0]) + A4(u[0]) + A4(d[0]) + A4(c[sw > 1 ? 1 : 0]) + 4) >> 3, 2047);
    const int xr = std::min(sw - 1, x + 1);
    return std::min((4 * A4(c[x]) + A4(u[x]) + A4(d[x]) + A4(c[x - 1]) + A4(c[xr]) + 4) >> 3, 2047);
}
static inline int pre_act(int ori, bool par, bool usey, int q0, int q1, int q2, int s0, int s1, int ys) {
    if (!par) return ori == 1 ? (usey ? (s0 + ys + 1) >> 1 : s0) : ori == 2 ? (usey ? (s0 + s1 + 2 * ys + 2) >> 2 : (s0 + s1 + 1) >> 1) : (usey ? ys : 0);
    if (!usey) return ori == 0 ? (4 * q0 + 2 * q1 + 2 * q2 + 4) >> 3 : ori == 1 ? (4 * q0 + q1 + q2 + 2 * s0 + 4) >> 3 : (6 * q0 + 2 * q1 + 2 * q2 + 3 * s0 + 3 * s1 + 8) >> 4;
    return ori == 0 ? (6 * q0 + 2 * q1 + 2 * q2 + 6 * ys + 8) >> 4 : ori == 1 ? (6 * q0 + q1 + q2 + 3 * s0 + 5 * ys + 8) >> 4 : (5 * q0 + q1 + q2 + 2 * s0 + 2 * s1 + 5 * ys + 8) >> 4;
}
static const int16_t kPreT[15] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192};   // half octaves
static inline uint8_t pre_elem(const PreRow& r, int x, int w, int nt) {
    const int q0 = r.par ? qpar(r, 0, x) : 0, q1 = r.par ? qpar(r, 1, x) : 0, q2 = r.par ? qpar(r, 2, x) : 0;
    const int s0 = r.nsib >= 1 ? sm3e(r.su[0], r.sc[0], r.sd[0], r.sw[0], x) : 0, s1 = r.nsib >= 2 ? sm3e(r.su[1], r.sc[1], r.sd[1], r.sw[1], x) : 0;
    const int ys = r.usey ? sm3e(r.yu, r.yc, r.yd, w, x) : 0;
    const int a = pre_act(r.ori, r.par, r.usey, q0, q1, q2, s0, s1, ys); int c = 0; for (int t = 0; t < nt; t++) c += a >= kPreT[t]; return uint8_t(c);
}
#if defined(__AVX2__) && !defined(PYR53_FASTCTX_SCALAR)
static inline __m128i a4_128(const int16_t* p) { return _mm_min_epi16(_mm_abs_epi16(_mm_loadu_si128((const __m128i*)p)), _mm_set1_epi16(4095)); }
static inline __m256i a4_256(const int16_t* p) { return _mm256_min_epi16(_mm256_abs_epi16(_mm256_loadu_si256((const __m256i*)p)), _mm256_set1_epi16(4095)); }
static inline __m256i qpar16(const int16_t* pc, const int16_t* pv, int px, bool own) {   // 16 children from 8 parents
    const __m128i c = a4_128(pc + px), l = a4_128(pc + px - 1), rr = a4_128(pc + px + 1), v = a4_128(pv + px); __m128i ev, od;
    if (own) { const __m128i base = _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(c, 2), _mm_slli_epi16(v, 1)), _mm_set1_epi16(4));
        ev = _mm_srli_epi16(_mm_add_epi16(base, _mm_slli_epi16(l, 1)), 3); od = _mm_srli_epi16(_mm_add_epi16(base, _mm_slli_epi16(rr, 1)), 3); }
    else { const __m128i base = _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(c, 1), v), _mm_set1_epi16(2));
        ev = _mm_srli_epi16(_mm_add_epi16(base, l), 2); od = _mm_srli_epi16(_mm_add_epi16(base, rr), 2); }
    return _mm256_min_epi16(_mm256_set_m128i(_mm_unpackhi_epi16(ev, od), _mm_unpacklo_epi16(ev, od)), _mm256_set1_epi16(2047));
}
static inline __m256i sm316(const int16_t* u, const int16_t* c, const int16_t* d, int x) {
    const __m256i s = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(a4_256(c + x), 2), _mm256_add_epi16(a4_256(u + x), a4_256(d + x))),
                                       _mm256_add_epi16(_mm256_add_epi16(a4_256(c + x - 1), a4_256(c + x + 1)), _mm256_set1_epi16(4)));
    return _mm256_min_epi16(_mm256_srli_epi16(s, 3), _mm256_set1_epi16(2047));
}
#endif
static void cls_row_pre(int16_t* const p[3], int pi, int W, const std::vector<BandIP>& bs, size_t bi, int y, int nc, uint8_t* kc) {
    const BandIP& b = bs[bi]; const int w = b.w, h = b.h; const int ori = int((bi - 1) % 3); const size_t grp = bi - size_t(ori);
    PreRow r{}; r.ori = ori; r.par = grp >= 4; r.usey = g_prectx == 2 && pi > 0; r.nsib = ori; const int16_t* P = p[pi]; const int nt = nc - 1;
    if (r.par) { const size_t pg = grp - 3; const int oo[3] = {ori, ori == 0 ? 1 : 0, ori == 2 ? 1 : 2}; const int dy = (y & 1) ? 1 : -1;
        for (int k = 0; k < 3; k++) { const BandIP& pb = bs[pg + size_t(oo[k])]; const int py = std::min(y >> 1, pb.h - 1), pyn = std::clamp(py + dy, 0, pb.h - 1);
            r.pc[k] = brow((int16_t*)P, W, pb, py); r.pv[k] = brow((int16_t*)P, W, pb, pyn); r.pw[k] = pb.w; } }
    for (int k = 0; k < r.nsib; k++) { const BandIP& sb = bs[grp + size_t(k)]; const int sy = std::min(y, sb.h - 1);
        r.su[k] = brow((int16_t*)P, W, sb, std::max(0, sy - 1)); r.sc[k] = brow((int16_t*)P, W, sb, sy); r.sd[k] = brow((int16_t*)P, W, sb, std::min(sb.h - 1, sy + 1)); r.sw[k] = sb.w; }
    if (r.usey) { r.yu = brow(p[0], W, b, std::max(0, y - 1)); r.yc = brow(p[0], W, b, y); r.yd = brow(p[0], W, b, std::min(h - 1, y + 1)); }
    int x = 0;
#if defined(__AVX2__) && !defined(PYR53_FASTCTX_SCALAR)
    if (r.par) {
        int lim = w - 16; for (int k = 0; k < r.nsib; k++) lim = std::min(lim, r.sw[k] - 17); if (r.usey) lim = std::min(lim, w - 17);
        int plim = 1 << 30; for (int k = 0; k < 3; k++) plim = std::min(plim, r.pw[k] - 9);   // parent loads up to px + 8
        for (; x < 16 && x < w; x++) kc[x] = pre_elem(r, x, w, nt);
        const __m256i one = _mm256_set1_epi16(1);
        for (; x <= lim && (x >> 1) <= plim; x += 16) { const int px = x >> 1;
            const __m256i q0 = qpar16(r.pc[0], r.pv[0], px, true), q1 = qpar16(r.pc[1], r.pv[1], px, false), q2 = qpar16(r.pc[2], r.pv[2], px, false);
            const __m256i s0 = r.nsib >= 1 ? sm316(r.su[0], r.sc[0], r.sd[0], x) : _mm256_setzero_si256(), s1 = r.nsib >= 2 ? sm316(r.su[1], r.sc[1], r.sd[1], x) : _mm256_setzero_si256();
            const __m256i ys = r.usey ? sm316(r.yu, r.yc, r.yd, x) : _mm256_setzero_si256();
            auto M = [](__m256i v, int k) { switch (k) { case 1: return v; case 2: return _mm256_slli_epi16(v, 1); case 3: return _mm256_add_epi16(_mm256_slli_epi16(v, 1), v); case 4: return _mm256_slli_epi16(v, 2);
                case 5: return _mm256_add_epi16(_mm256_slli_epi16(v, 2), v); case 6: return _mm256_add_epi16(_mm256_slli_epi16(v, 2), _mm256_slli_epi16(v, 1)); default: return _mm256_setzero_si256(); } };
            __m256i a;
            if (!r.usey) {
                if (ori == 0) a = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(M(q0, 4), M(q1, 2)), _mm256_add_epi16(M(q2, 2), _mm256_set1_epi16(4))), 3);
                else if (ori == 1) a = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(M(q0, 4), _mm256_add_epi16(q1, q2)), _mm256_add_epi16(M(s0, 2), _mm256_set1_epi16(4))), 3);
                else a = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(M(q0, 6), M(q1, 2)), _mm256_add_epi16(M(q2, 2), M(s0, 3))), _mm256_add_epi16(M(s1, 3), _mm256_set1_epi16(8))), 4); }
            else {
                if (ori == 0) a = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(M(q0, 6), M(q1, 2)), _mm256_add_epi16(_mm256_add_epi16(M(q2, 2), M(ys, 6)), _mm256_set1_epi16(8))), 4);
                else if (ori == 1) a = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(M(q0, 6), _mm256_add_epi16(q1, q2)), M(s0, 3)), _mm256_add_epi16(M(ys, 5), _mm256_set1_epi16(8))), 4);
                else a = _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(M(q0, 5), _mm256_add_epi16(q1, q2)), _mm256_add_epi16(M(s0, 2), M(s1, 2))), _mm256_add_epi16(M(ys, 5), _mm256_set1_epi16(8))), 4); }
            __m256i c = _mm256_setzero_si256();
            for (int t = 0; t < nt; t++) c = _mm256_sub_epi16(c, _mm256_cmpgt_epi16(a, _mm256_set1_epi16(int16_t(kPreT[t] - 1))));
            const __m256i pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(c, c), 0x08);
            _mm_storeu_si128((__m128i*)(kc + x), _mm256_castsi256_si128(pk)); (void)one; }
    }
#endif
    for (; x < w; x++) kc[x] = pre_elem(r, x, w, nt);
}

// Fast 64-bit branchless-refill Rice bit writer & reader (4 independent lanes!)
struct FastBW {
    uint8_t* p; uint64_t acc = 0; int n = 0;
    inline void put(uint64_t v, int bits) {
        acc |= v << n; n += bits;
        std::memcpy(p, &acc, 8);
        const int b = n >> 3; p += b; acc >>= (b << 3); n &= 7;
    }
    inline void put_rice(uint32_t z, int k) {
        const uint32_t q = z >> k;
        if (__builtin_expect(q < 24u, 1)) {
            const uint64_t code = (1ull << q) | (uint64_t(z & ((1u << k) - 1u)) << (q + 1));
            put(code, int(q) + 1 + k);
        } else {
            put(0, 24);
            put(z, 16);
        }
    }
    inline uint8_t* flush() {
        if (n) { *p++ = uint8_t(acc); acc = 0; n = 0; }
        return p;
    }
};

struct FastBR {
    const uint8_t* p; uint64_t bitpos = 0;
    inline uint32_t get_rice(int k) {
        uint64_t w; std::memcpy(&w, p + (bitpos >> 3), 8);
        w >>= (bitpos & 7);
        const int q = w ? __builtin_ctzll(w) : 64;
        if (__builtin_expect(q < 24, 1)) {
            bitpos += uint64_t(q + 1 + k);
            const uint32_t rem = uint32_t((w >> (q + 1)) & ((1ull << k) - 1ull));
            return (uint32_t(q) << k) | rem;
        }
        bitpos += 24;
        std::memcpy(&w, p + (bitpos >> 3), 8);
        w >>= (bitpos & 7);
        bitpos += 16;
        return uint32_t(w & 0xFFFFu);
    }
};

static inline bool fastrice_band(const BandIP& b, size_t bi) {
    return g_fastrice > 0 && bi > 0 && (b.l + 1 >= g_frlev);
}

// FASTRICE=1: Pure 4-lane Rice with per-class optimal k[0..nc-1] (0 tables, ~5 bytes header!)
static void enc_fastrice(Out& o, int16_t* const p[3], int pi, int W, int H, const std::vector<BandIP>& bs, size_t bi) {
    const BandIP& b = bs[bi]; const size_t n = (size_t)b.w * b.h; const int nc = prectx_nc(n);
    thread_local std::vector<uint16_t> z; thread_local std::vector<uint8_t> kc;
    z.resize(n); kc.resize(n + 32);
    long long cost[16][13] = {};
    for (int y = 0; y < b.h; y++) {
        uint8_t* kr = &kc[(size_t)y * b.w];
        if (g_fastctx) cls_row_fast(p, pi, W, H, bs, bi, y, nc, kr, g_pc);
        else cls_row_pre(p, pi, W, bs, bi, y, nc, kr);
        const int16_t* r = brow(p[pi], W, b, y); uint16_t* zr = &z[(size_t)y * b.w];
        for (int x = 0; x < b.w; x++) {
            const uint16_t zv = zz16(r[x]); zr[x] = zv;
            const int c = kr[x];
            for (int k = 0; k <= 12; k++) cost[c][k] += rice_cost(zv, k);
        }
    }
    uint8_t ks[16] = {};
    for (int c = 0; c < nc; c++) {
        int bk = 0; for (int k = 1; k <= 12; k++) if (cost[c][k] < cost[c][bk]) bk = k;
        ks[c] = uint8_t(bk);
    }
    thread_local std::vector<uint8_t> lb[4];
    const size_t cap = (n / 4 + 16) * 6 + 32;
    for (int l = 0; l < 4; l++) lb[l].resize(cap);
    FastBW bw[4] = {{lb[0].data()}, {lb[1].data()}, {lb[2].data()}, {lb[3].data()}};
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        bw[0].put_rice(z[i + 0], ks[kc[i + 0]]);
        bw[1].put_rice(z[i + 1], ks[kc[i + 1]]);
        bw[2].put_rice(z[i + 2], ks[kc[i + 2]]);
        bw[3].put_rice(z[i + 3], ks[kc[i + 3]]);
    }
    for (; i < n; i++) bw[i & 3].put_rice(z[i], ks[kc[i]]);
    o.u8(8); o.u8(uint8_t(nc));
    for (int c = 0; c < nc; c += 2) o.u8(uint8_t(ks[c] | (ks[c + 1] << 4)));
    for (int l = 0; l < 4; l++) {
        const size_t sz = size_t(bw[l].flush() - lb[l].data());
        o.var(sz); o.raw(lb[l].data(), sz);
    }
}

static void dec_fastrice(In& in, int16_t* const p[3], int pi, int W, int H, const std::vector<BandIP>& bs, size_t bi) {
    const BandIP& b = bs[bi]; int16_t* P = p[pi];
    if (in.u8() != 8) throw std::runtime_error("fastrice mode");
    const int nc = in.u8();
    uint8_t ks[16] = {};
    for (int c = 0; c < nc; c += 2) { uint8_t v = in.u8(); ks[c] = v & 15; ks[c + 1] = v >> 4; }
    thread_local std::vector<uint8_t> lb[4];
    FastBR br[4];
    for (int l = 0; l < 4; l++) {
        size_t sz = in.var();
        lb[l].resize(sz + 16);
        if (sz) std::memcpy(lb[l].data(), in.take(sz), sz);
        std::memset(lb[l].data() + sz, 0, 16);
        br[l] = FastBR{lb[l].data(), 0};
    }
    thread_local std::vector<uint8_t> kc; kc.resize(b.w + 32);
    int lane = 0;
    for (int y = 0; y < b.h; y++) {
        if (g_fastctx) cls_row_fast(p, pi, W, H, bs, bi, y, nc, kc.data(), g_pc);
        else cls_row_pre(p, pi, W, bs, bi, y, nc, kc.data());
        int16_t* r = brow(P, W, b, y);
        int x = 0;
        if (lane == 0) {
            for (; x + 4 <= b.w; x += 4) {
                r[x + 0] = unzz16(uint16_t(br[0].get_rice(ks[kc[x + 0]])));
                r[x + 1] = unzz16(uint16_t(br[1].get_rice(ks[kc[x + 1]])));
                r[x + 2] = unzz16(uint16_t(br[2].get_rice(ks[kc[x + 2]])));
                r[x + 3] = unzz16(uint16_t(br[3].get_rice(ks[kc[x + 3]])));
            }
        }
        for (; x < b.w; x++) {
            r[x] = unzz16(uint16_t(br[lane].get_rice(ks[kc[x]])));
            lane = (lane + 1) & 3;
        }
    }
}

// FASTRICE=2: Hybrid! Classes 0..1 -> 2-table FSE4 (fits completely in L1d: 16 KB!), Classes 2..nc-1 -> 4-lane fast Rice!
static void enc_hybrid(Out& o, int16_t* const p[3], int pi, int W, int H, const std::vector<BandIP>& bs, size_t bi, std::vector<uint8_t>& t) {
    const BandIP& b = bs[bi]; const size_t n = (size_t)b.w * b.h; const int nc = prectx_nc(n);
    thread_local std::vector<uint16_t> zf[2], zr_buf;
    thread_local std::vector<uint8_t> kr_buf, kc;
    zf[0].clear(); zf[1].clear(); zr_buf.clear(); kr_buf.clear(); kc.resize(b.w + 32);
    long long cost[16][13] = {};
    for (int y = 0; y < b.h; y++) {
        if (g_fastctx) cls_row_fast(p, pi, W, H, bs, bi, y, nc, kc.data(), g_pc);
        else cls_row_pre(p, pi, W, bs, bi, y, nc, kc.data());
        const int16_t* r = brow(p[pi], W, b, y);
        for (int x = 0; x < b.w; x++) {
            const uint16_t zv = zz16(r[x]);
            const uint8_t c = kc[x];
            if (c < 2) zf[c].push_back(zv);
            else {
                zr_buf.push_back(zv); kr_buf.push_back(c);
                for (int k = 0; k <= 12; k++) cost[c][k] += rice_cost(zv, k);
            }
        }
    }
    uint8_t ks[16] = {};
    for (int c = 2; c < nc; c++) {
        int bk = 0; for (int k = 1; k <= 12; k++) if (cost[c][k] < cost[c][bk]) bk = k;
        ks[c] = uint8_t(bk);
    }
    o.u8(9); o.u8(uint8_t(nc));
    // 2 FSE4 streams for classes 0 and 1
    for (int c = 0; c < 2; c++) { o.var(zf[c].size()); if (!zf[c].empty()) put_stream_esc(o, zf[c].data(), zf[c].size(), t); }
    // 4-lane Rice for classes 2..nc-1
    for (int c = 2; c < nc; c += 2) o.u8(uint8_t(ks[c] | (ks[c + 1] << 4)));
    const size_t nr = zr_buf.size();
    o.var(nr);
    if (nr) {
        thread_local std::vector<uint8_t> lb[4];
        const size_t cap = (nr / 4 + 16) * 6 + 32;
        for (int l = 0; l < 4; l++) lb[l].resize(cap);
        FastBW bw[4] = {{lb[0].data()}, {lb[1].data()}, {lb[2].data()}, {lb[3].data()}};
        size_t i = 0;
        for (; i + 4 <= nr; i += 4) {
            bw[0].put_rice(zr_buf[i + 0], ks[kr_buf[i + 0]]);
            bw[1].put_rice(zr_buf[i + 1], ks[kr_buf[i + 1]]);
            bw[2].put_rice(zr_buf[i + 2], ks[kr_buf[i + 2]]);
            bw[3].put_rice(zr_buf[i + 3], ks[kr_buf[i + 3]]);
        }
        for (; i < nr; i++) bw[i & 3].put_rice(zr_buf[i], ks[kr_buf[i]]);
        for (int l = 0; l < 4; l++) {
            const size_t sz = size_t(bw[l].flush() - lb[l].data());
            o.var(sz); o.raw(lb[l].data(), sz);
        }
    }
}

static void dec_hybrid(In& in, int16_t* const p[3], int pi, int W, int H, const std::vector<BandIP>& bs, size_t bi) {
    const BandIP& b = bs[bi]; int16_t* P = p[pi];
    if (in.u8() != 9) throw std::runtime_error("hybrid mode");
    const int nc = in.u8();
    thread_local std::vector<uint16_t> zf[2];
    double tf = now();
    for (int c = 0; c < 2; c++) { size_t m = in.var(); zf[c].resize(m); if (m) get_stream(in, zf[c].data(), m); }
    g_tf += now() - tf;
    uint8_t ks[16] = {};
    for (int c = 2; c < nc; c += 2) { uint8_t v = in.u8(); ks[c] = v & 15; ks[c + 1] = v >> 4; }
    const size_t nr = in.var();
    thread_local std::vector<uint8_t> lb[4];
    FastBR br[4];
    if (nr) {
        for (int l = 0; l < 4; l++) {
            size_t sz = in.var(); lb[l].resize(sz + 16);
            if (sz) std::memcpy(lb[l].data(), in.take(sz), sz);
            std::memset(lb[l].data() + sz, 0, 16);
            br[l] = FastBR{lb[l].data(), 0};
        }
    }
    const uint16_t* pf0 = zf[0].data();
    const uint16_t* pf1 = zf[1].data();
    thread_local std::vector<uint8_t> kc; kc.resize(b.w + 32);
    int rlane = 0;
    for (int y = 0; y < b.h; y++) {
        if (g_fastctx) cls_row_fast(p, pi, W, H, bs, bi, y, nc, kc.data(), g_pc);
        else cls_row_pre(p, pi, W, bs, bi, y, nc, kc.data());
        int16_t* r = brow(P, W, b, y);
        for (int x = 0; x < b.w; x++) {
            const uint8_t c = kc[x];
            if (c == 0) r[x] = unzz16(*pf0++);
            else if (c == 1) r[x] = unzz16(*pf1++);
            else { r[x] = unzz16(uint16_t(br[rlane].get_rice(ks[c]))); rlane = (rlane + 1) & 3; }
        }
    }
}


// QUADCTX=1: 1 context per 2x2 quad from 3x3-smoothed ParCache (computed ONCE per parent level!).
// All 4 corners of a 2x2 quad [TL, TR, BL, BR] are coded/decoded by the 4 FSE4 lanes using ONE shared table pointer d.T[c]!
static void fill_par_kc(const int16_t* P, int W, int H, int pi, const std::vector<BandIP>& bs, size_t bi, int nc, std::vector<uint8_t>& kcp, int& pw_out, int& ph_out) {
    const int ori = int((bi - 1) % 3); const size_t grp = bi - size_t(ori);
    const int nt = nc - 1;
    if (grp < 4) {
        pw_out = (bs[bi].w + 1) >> 1; ph_out = (bs[bi].h + 1) >> 1;
        kcp.assign(size_t(pw_out) * ph_out + 32, 0);
        return;
    }
    g_pc.ensure(P, W, H, pi, bs, grp - 3, 12); // 3x3-smoothed ParCache once per level!
    pw_out = g_pc.pw; ph_out = g_pc.ph;
    const size_t n = size_t(pw_out) * ph_out;
    kcp.resize(n + 32);
    const int16_t* src = g_pc.m[ori].data();
    size_t i = 0;
#if defined(__AVX2__) && !defined(PYR53_FASTCTX_SCALAR)
    for (; i + 16 <= n; i += 16) {
        const __m256i a = _mm256_loadu_si256((const __m256i*)(src + i));
        _mm_storeu_si128((__m128i*)(kcp.data() + i), act16_to_cls_avx2(a, nt));
    }
#endif
    for (; i < n; i++) kcp[i] = act1_to_cls(src[i], nt);
}

// QSTAT=1: per detail level, QUADCTX bands: symbols, total bytes, header bytes (tableLog, mask, NCount); printed at exit
static double g_qn[8], g_qb[8], g_qh[8], g_qall;
static struct QStat { ~QStat() { if (!getenv("QSTAT")) return; double tb = 0; for (int l = 0; l < 8; l++) tb += g_qb[l];
    fprintf(stderr, "QSTAT level  symbols  bytes  header  header%%ofLevel  levelShare%%ofFile  header%%ofFile\n");
    for (int l = 0; l < 8; l++) if (g_qn[l]) fprintf(stderr, "QSTAT %d %12.0f %10.0f %8.0f %8.2f %8.2f %8.3f\n", l + 1, g_qn[l], g_qb[l], g_qh[l], 100 * g_qh[l] / g_qb[l], 100 * g_qb[l] / g_qall, 100 * g_qh[l] / g_qall); } } g_qstat_printer;
static void enc_quadctx_sw(Out& o, int16_t* const p[3], int pi, int W, int H, const std::vector<BandIP>& bs, size_t bi, std::vector<uint8_t>& t) {
    const BandIP& b = bs[bi]; const int w = b.w, h = b.h; const size_t n = (size_t)w * h; const int nc = prectx_nc(n);
    if (n < 4) {
        thread_local std::vector<uint16_t> zr; zr.resize(n);
        size_t k = 0;
        for (int y = 0; y < h; y++) { const int16_t* r = brow(p[pi], W, b, y); for (int x = 0; x < w; x++) zr[k++] = zz16(r[x]); }
        o.u8(0); o.raw(zr.data(), n * 2); return;
    }
    thread_local std::vector<uint16_t> z;
    thread_local std::vector<uint8_t> kc, kcp, qcls;
    thread_local std::vector<uint32_t> ex;
    thread_local std::vector<unsigned> cnt;
    int pw = 0, ph = 0;
    fill_par_kc(p[pi], W, H, pi, bs, bi, nc, kcp, pw, ph);

    z.resize(n);
    ex.clear();
    cnt.assign((size_t)nc * 1024, 0);
    unsigned nk[16] = {0}, mx[16] = {0};
    const bool even_w = (w & 1) == 0;
    const size_t nq_even = even_w ? (size_t(w >> 1) * size_t(h >> 1)) : 0;
    if (even_w) qcls.resize(nq_even);
    else kc.resize(n + 32);

    size_t k = 0, qi = 0;
    uint16_t* __restrict zp = z.data();
    unsigned* __restrict cntp = cnt.data();
    int y = 0;
    const int q_even_w = (w & ~1);
    const int lim_x_base = std::min(q_even_w, pw * 2);

    for (; y + 2 <= h; y += 2) {
        const int16_t* r0 = brow(p[pi], W, b, y);
        const int16_t* r1 = brow(p[pi], W, b, y + 1);
        const uint8_t* kr = kcp.data() + size_t(std::min(y >> 1, ph - 1)) * pw;
        int x = 0;
#if defined(__AVX2__) && !defined(PYR53_FASTCTX_SCALAR)
        const __m256i v_cap = _mm256_set1_epi16(1022);
        const int lim_v = lim_x_base & ~15;
        for (; x < lim_v; x += 16) {
            const __m256i a0 = _mm256_loadu_si256((const __m256i*)(r0 + x));
            const __m256i a1 = _mm256_loadu_si256((const __m256i*)(r1 + x));
            const __m256i z0 = _mm256_xor_si256(_mm256_slli_epi16(a0, 1), _mm256_srai_epi16(a0, 15));
            const __m256i z1 = _mm256_xor_si256(_mm256_slli_epi16(a1, 1), _mm256_srai_epi16(a1, 15));
            // Pack 2x2 quads: [r0[0],r0[1],r1[0],r1[1]], [r0[2],r0[3],r1[2],r1[3]], ...
            const __m256i lo = _mm256_unpacklo_epi32(z0, z1);
            const __m256i hi = _mm256_unpackhi_epi32(z0, z1);
            const __m256i q_a = _mm256_permute2x128_si256(lo, hi, 0x20);
            const __m256i q_b = _mm256_permute2x128_si256(lo, hi, 0x31);
            _mm256_storeu_si256((__m256i*)(zp + k), q_a);
            _mm256_storeu_si256((__m256i*)(zp + k + 16), q_b);
            const __m256i mxv = _mm256_max_epu16(z0, z1);
            const int has_esc = _mm256_movemask_epi8(_mm256_cmpeq_epi16(_mm256_max_epu16(mxv, v_cap), v_cap)) != -1;
            if (__builtin_expect(has_esc, 0)) {
                for (int j = 0; j < 32; ++j) {
                    if (zp[k + j] >= 1023) { ex.push_back(zp[k + j] - 1023u); zp[k + j] = 1023; }
                }
            }
            const uint8_t* kp = kr + (x >> 1);
            if (even_w) {
                memcpy(qcls.data() + qi, kp, 8);
                qi += 8;
            } else {
                uint8_t* kd = kc.data() + k;
                for (int j = 0; j < 8; ++j) { uint8_t c = kp[j]; kd[j*4]=c; kd[j*4+1]=c; kd[j*4+2]=c; kd[j*4+3]=c; }
            }
            for (int j = 0; j < 8; ++j) {
                const uint8_t c = kp[j];
                unsigned* ck = cntp + size_t(c) * 1024;
                const uint16_t* q = zp + k + j * 4;
                ck[q[0]]++; ck[q[1]]++; ck[q[2]]++; ck[q[3]]++;
                nk[c] += 4;
            }
            k += 32;
        }
#endif
        for (; x + 2 <= w; x += 2) {
            const uint8_t c = kr[std::min(x >> 1, pw - 1)];
            uint16_t s0 = zz16(r0[x]), s1 = zz16(r0[x + 1]), s2 = zz16(r1[x]), s3 = zz16(r1[x + 1]);
            if (__builtin_expect((s0 | s1 | s2 | s3) >= 1023, 0)) {
                if (s0 >= 1023) { ex.push_back(s0 - 1023u); s0 = 1023; }
                if (s1 >= 1023) { ex.push_back(s1 - 1023u); s1 = 1023; }
                if (s2 >= 1023) { ex.push_back(s2 - 1023u); s2 = 1023; }
                if (s3 >= 1023) { ex.push_back(s3 - 1023u); s3 = 1023; }
            }
            zp[k] = s0; zp[k + 1] = s1; zp[k + 2] = s2; zp[k + 3] = s3;
            if (even_w) qcls[qi++] = c;
            else { kc[k] = c; kc[k + 1] = c; kc[k + 2] = c; kc[k + 3] = c; }
            unsigned* ck = cntp + size_t(c) * 1024;
            ck[s0]++; ck[s1]++; ck[s2]++; ck[s3]++;
            nk[c] += 4;
            k += 4;
        }
        if (x < w) {
            const uint8_t c = kr[std::min(x >> 1, pw - 1)];
            uint16_t s0 = zz16(r0[x]), s1 = zz16(r1[x]);
            if (s0 >= 1023) { ex.push_back(s0 - 1023u); s0 = 1023; }
            if (s1 >= 1023) { ex.push_back(s1 - 1023u); s1 = 1023; }
            zp[k] = s0; kc[k] = c; ++k;
            zp[k] = s1; kc[k] = c; ++k;
            unsigned* ck = cntp + size_t(c) * 1024;
            ck[s0]++; ck[s1]++; nk[c] += 2;
        }
    }
    const size_t quad_end = k;
    if (y < h) {
        const int16_t* r0 = brow(p[pi], W, b, y);
        const uint8_t* kr = kcp.data() + size_t(std::min(y >> 1, ph - 1)) * pw;
        if (even_w) kc.resize(n + 32);
        for (int x = 0; x < w; x++) {
            const uint8_t c = kr[std::min(x >> 1, pw - 1)];
            uint16_t s0 = zz16(r0[x]);
            if (s0 >= 1023) { ex.push_back(s0 - 1023u); s0 = 1023; }
            zp[k] = s0; kc[k] = c; ++k;
            cntp[size_t(c) * 1024 + s0]++; nk[c]++;
        }
    }

    o.var(ex.size());
    for (uint32_t e : ex) o.var(e);

    // Build FSE4 CTables & encode with register-resident 4-lane states + 1 table lookup per 2x2 quad!
    unsigned present = 0, tl = 5;
    static const unsigned ctl = getenv("CTXTL") ? atoi(getenv("CTXTL")) : ctx_tl_default();
    const unsigned tcap = std::min(ctl, std::max(9u, bwv(uint32_t(n)) - 1 - 4));
    for (int c = 0; c < nc; c++) {
        if (!nk[c]) continue;
        present |= 1u << c;
        unsigned* ck = cntp + size_t(c) * 1024;
        int distinct = 0;
        for (unsigned v = 0; v < 1024; ++v) if (ck[v]) { mx[c] = v; distinct++; }
        if (distinct == 1) { unsigned v = mx[c] ? 0 : 1; ck[v] = 1; nk[c]++; mx[c] = std::max(mx[c], v); }
        tl = std::max(tl, FSE_optimalTableLog(tcap, nk[c], mx[c]));
    }
    t.resize(n * 2 + 1024 + 600 * nc);
    size_t hd = 0; uint8_t* dst = t.data(); const size_t cap = t.size();
    dst[hd++] = uint8_t(tl); dst[hd++] = uint8_t(present); dst[hd++] = uint8_t(present >> 8);
    thread_local std::vector<FSE_CTable> ct(16 * FSE_CTABLE_SIZE_U32(13, 1023));
    const size_t cts = FSE_CTABLE_SIZE_U32(13, 1023);
    const U16* stT[16];
    const FSE_symbolCompressionTransform* sTT[16];
    for (int c = 0; c < nc; c++) {
        if (!(present >> c & 1)) continue;
        short norm[1024];
        if (FSE_isError(FSE_normalizeCount(norm, tl, cntp + size_t(c) * 1024, nk[c], mx[c]))) throw std::runtime_error("normalize");
        size_t hh = FSE_writeNCount(dst + hd, cap - hd, norm, mx[c], tl);
        if (FSE_isError(hh)) throw std::runtime_error("ncount");
        hd += hh;
        if (getenv("QSTAT")) g_qh[b.l] += hh;
        FSE_CTable* ct_c = &ct[c * cts];
        if (FSE_isError(FSE_buildCTableU16(ct_c, norm, mx[c], tl))) throw std::runtime_error("ctable");
        FSE_CState_t tmpst; FSE_initCState(&tmpst, ct_c);
        stT[c] = (const U16*)tmpst.stateTable;
        sTT[c] = (const FSE_symbolCompressionTransform*)tmpst.symbolTT;
    }

    BIT_CStream_t bc;
    if (FSE_isError(BIT_initCStream(&bc, dst + hd, cap - hd))) throw std::runtime_error("bitstream");
    FSE_CState_t st[4];
    size_t i = n;
    auto cls_at = [&](size_t idx) -> uint8_t { return (even_w && idx < quad_end) ? qcls[idx >> 2] : kc[idx]; };
    for (size_t j = 0; j < 4; ++j) { --i; FSE_initCState2(&st[i & 3], &ct[cls_at(i) * cts], zp[i]); }
    ptrdiff_t v0 = st[0].value, v1 = st[1].value, v2 = st[2].value, v3 = st[3].value;
    ptrdiff_t* vs[4] = {&v0, &v1, &v2, &v3};

    while (i > 0 && (i & 3)) {
        --i;
        const uint8_t c = cls_at(i);
        ptrdiff_t& v = *vs[i & 3];
        const FSE_symbolCompressionTransform tt = sTT[c][zp[i]];
        const U32 nb = (U32)((v + tt.deltaNbBits) >> 16);
        BIT_addBits(&bc, v, nb);
        v = stT[c][(v >> nb) + tt.deltaFindState];
        if ((i & 3) == 0) BIT_flushBits(&bc);
    }
    // Tail after quad_end (if h is odd) or all symbols if w is odd
    const size_t fast_stop = even_w ? quad_end : 0;
    for (; i > fast_stop; i -= 4) {
        { const uint8_t c = cls_at(i - 1); const auto tt = sTT[c][zp[i - 1]]; const U32 nb = (U32)((v3 + tt.deltaNbBits) >> 16); BIT_addBits(&bc, v3, nb); v3 = stT[c][(v3 >> nb) + tt.deltaFindState]; }
        { const uint8_t c = cls_at(i - 2); const auto tt = sTT[c][zp[i - 2]]; const U32 nb = (U32)((v2 + tt.deltaNbBits) >> 16); BIT_addBits(&bc, v2, nb); v2 = stT[c][(v2 >> nb) + tt.deltaFindState]; }
        { const uint8_t c = cls_at(i - 3); const auto tt = sTT[c][zp[i - 3]]; const U32 nb = (U32)((v1 + tt.deltaNbBits) >> 16); BIT_addBits(&bc, v1, nb); v1 = stT[c][(v1 >> nb) + tt.deltaFindState]; }
        { const uint8_t c = cls_at(i - 4); const auto tt = sTT[c][zp[i - 4]]; const U32 nb = (U32)((v0 + tt.deltaNbBits) >> 16); BIT_addBits(&bc, v0, nb); v0 = stT[c][(v0 >> nb) + tt.deltaFindState]; }
        BIT_flushBits(&bc);
    }
    if (even_w) {
        // Ultra-fast 2x2 quad loop: ONE class + ONE table lookup per 4 symbols, 4 register states!
        const uint8_t* __restrict qp = qcls.data();
        for (; i >= 4; i -= 4) {
            const uint8_t c = qp[(i - 4) >> 2];
            const U16* __restrict stTab = stT[c];
            const FSE_symbolCompressionTransform* __restrict symTT = sTT[c];
            const FSE_symbolCompressionTransform tt3 = symTT[zp[i - 1]];
            const FSE_symbolCompressionTransform tt2 = symTT[zp[i - 2]];
            const FSE_symbolCompressionTransform tt1 = symTT[zp[i - 3]];
            const FSE_symbolCompressionTransform tt0 = symTT[zp[i - 4]];
            const U32 nb3 = (U32)((v3 + tt3.deltaNbBits) >> 16);
            const U32 nb2 = (U32)((v2 + tt2.deltaNbBits) >> 16);
            const U32 nb1 = (U32)((v1 + tt1.deltaNbBits) >> 16);
            const U32 nb0 = (U32)((v0 + tt0.deltaNbBits) >> 16);
            BIT_addBits(&bc, v3, nb3); v3 = stTab[(v3 >> nb3) + tt3.deltaFindState];
            BIT_addBits(&bc, v2, nb2); v2 = stTab[(v2 >> nb2) + tt2.deltaFindState];
            BIT_addBits(&bc, v1, nb1); v1 = stTab[(v1 >> nb1) + tt1.deltaFindState];
            BIT_addBits(&bc, v0, nb0); v0 = stTab[(v0 >> nb0) + tt0.deltaFindState];
            BIT_flushBits(&bc);
        }
    }
    st[0].value = v0; st[1].value = v1; st[2].value = v2; st[3].value = v3;
    for (size_t j = 4; j-- > 0;) FSE_flushCState(&bc, &st[j]);
    size_t cs = BIT_closeCStream(&bc);
    if (!cs) throw std::runtime_error("overflow");
    o.u8(8); o.var(hd + cs); o.raw(t.data(), hd + cs);
}

static void dec_quadctx_sw(In& in, int16_t* const p[3], int pi, int W, int H, const std::vector<BandIP>& bs, size_t bi) {
    const BandIP& b = bs[bi]; const int w = b.w, h = b.h; const size_t n = (size_t)w * h; const int nc = prectx_nc(n);
    int16_t* P = p[pi];
    if (n < 4) {
        if (in.u8() != 0) throw std::runtime_error("quad raw");
        const uint8_t* q = in.take(n * 2);
        size_t k = 0;
        for (int y = 0; y < h; y++) { int16_t* r = brow(P, W, b, y); for (int x = 0; x < w; x++) { uint16_t v; memcpy(&v, q + 2 * k++, 2); r[x] = unzz16(v); } }
        return;
    }
    size_t ne = in.var(); if (ne > n) throw std::runtime_error("escapes");
    thread_local std::vector<uint32_t> ex; ex.resize(ne);
    for (auto& e : ex) { e = uint32_t(in.var()); if (e + 1023u > 65535u) throw std::runtime_error("escape value"); }
    size_t je = 0;
    thread_local CtxDec d; thread_local std::vector<uint8_t> kcp;
    int pw = 0, ph = 0;
    fill_par_kc(P, W, H, pi, bs, bi, nc, kcp, pw, ph);
    dec_ctxsw_init_unzz(in, d, nc);

    uint32_t L0 = d.st[0], L1 = d.st[1], L2 = d.st[2], L3 = d.st[3];
    BIT_DStream_t bd = d.bd;
    const uint32_t* const* TT = d.T;
    size_t pos = 0;

    auto dec_one = [&](uint32_t& Lk, const uint32_t* T) __attribute__((always_inline)) -> int16_t {
        const uint32_t e = T[Lk];
        Lk = (e & 0xffffu) + uint32_t(BIT_readBits(&bd, (e >> 16) & 15));
        int16_t val = int16_t(int32_t(e) >> 20);
        if (__builtin_expect(val == -512 && je < ne, 0)) val = unzz16(uint16_t(1023 + ex[je++]));
        return val;
    };

    int y = 0;
    const int q_even_w = (w & ~1);
    for (; y + 2 <= h; y += 2) {
        int16_t* r0 = brow(P, W, b, y);
        int16_t* r1 = brow(P, W, b, y + 1);
        const uint8_t* kr = kcp.data() + size_t(std::min(y >> 1, ph - 1)) * pw;
        int x = 0;
        if ((pos & 3) == 0) {
            // Fast path: 4 corners of 2x2 quad decoded from ONE shared table pointer T!
            const int lim_x = std::min(q_even_w, pw * 2);
            for (; x < lim_x; x += 2) {
                BIT_reloadDStream(&bd);
                const uint32_t* T = TT[kr[x >> 1]];
                const uint32_t e0 = T[L0], e1 = T[L1], e2 = T[L2], e3 = T[L3];
                L0 = (e0 & 0xffffu) + uint32_t(BIT_readBits(&bd, (e0 >> 16) & 15));
                L1 = (e1 & 0xffffu) + uint32_t(BIT_readBits(&bd, (e1 >> 16) & 15));
                L2 = (e2 & 0xffffu) + uint32_t(BIT_readBits(&bd, (e2 >> 16) & 15));
                L3 = (e3 & 0xffffu) + uint32_t(BIT_readBits(&bd, (e3 >> 16) & 15));
                r0[x]     = int16_t(int32_t(e0) >> 20);
                r0[x + 1] = int16_t(int32_t(e1) >> 20);
                r1[x]     = int16_t(int32_t(e2) >> 20);
                r1[x + 1] = int16_t(int32_t(e3) >> 20);
            }
            if (__builtin_expect(je < ne, 0)) {
                for (int xi = 0; xi < x; xi++) {
                    if (r0[xi] == -512 && je < ne) r0[xi] = unzz16(uint16_t(1023 + ex[je++]));
                    if (r1[xi] == -512 && je < ne) r1[xi] = unzz16(uint16_t(1023 + ex[je++]));
                }
            }
            pos += size_t(x) * 2;
        }
        // Remaining even quads (if w > 2*pw or pos%4 != 0) + odd last column
        uint32_t* Ls[4] = {&L0, &L1, &L2, &L3};
        for (; x + 2 <= w; x += 2) {
            const uint32_t* T = TT[kr[std::min(x >> 1, pw - 1)]];
            BIT_reloadDStream(&bd);
            r0[x]     = dec_one(*Ls[pos & 3], T); ++pos;
            r0[x + 1] = dec_one(*Ls[pos & 3], T); ++pos;
            r1[x]     = dec_one(*Ls[pos & 3], T); ++pos;
            r1[x + 1] = dec_one(*Ls[pos & 3], T); ++pos;
        }
        if (x < w) {
            const uint32_t* T = TT[kr[std::min(x >> 1, pw - 1)]];
            BIT_reloadDStream(&bd);
            r0[x] = dec_one(*Ls[pos & 3], T); ++pos;
            r1[x] = dec_one(*Ls[pos & 3], T); ++pos;
        }
    }
    if (y < h) {
        int16_t* r0 = brow(P, W, b, y);
        const uint8_t* kr = kcp.data() + size_t(std::min(y >> 1, ph - 1)) * pw;
        uint32_t* Ls[4] = {&L0, &L1, &L2, &L3};
        for (int x = 0; x < w; x++) {
            BIT_reloadDStream(&bd);
            r0[x] = dec_one(*Ls[pos & 3], TT[kr[std::min(x >> 1, pw - 1)]]); ++pos;
        }
    }
    if (je != ne) throw std::runtime_error("quad escape count");
}


static void enc_prectx_sw(Out& o, int16_t* const p[3], int pi, int W, int H, const std::vector<BandIP>& bs, size_t bi, std::vector<uint8_t>& t) {
    const BandIP& b = bs[bi]; const size_t n = (size_t)b.w * b.h; const int nc = prectx_nc(n);
    thread_local std::vector<uint16_t> z; thread_local std::vector<uint8_t> kc; ParCache& pc = g_pc; z.resize(n); kc.resize(n + 32);
    for (int y = 0; y < b.h; y++) { if (g_fastctx) cls_row_fast(p, pi, W, H, bs, bi, y, nc, &kc[(size_t)y * b.w], pc); else cls_row_pre(p, pi, W, bs, bi, y, nc, &kc[(size_t)y * b.w]);
        const int16_t* r = brow(p[pi], W, b, y); uint16_t* zr = &z[(size_t)y * b.w]; for (int x = 0; x < b.w; x++) zr[x] = zz16(r[x]); }
    if (n < 4) { o.u8(0); o.raw(z.data(), n * 2); return; }
    size_t ne = 0; for (size_t i = 0; i < n; ++i) ne += z[i] >= 1023;
    o.var(ne); if (ne) for (size_t i = 0; i < n; ++i) if (z[i] >= 1023) { o.var(z[i] - 1023u); z[i] = 1023; }
    enc_ctxsw_stream(o, z.data(), kc.data(), n, nc, t);
}
static void dec_prectx_sw(In& in, int16_t* const p[3], int pi, int W, int H, const std::vector<BandIP>& bs, size_t bi) {
    const BandIP& b = bs[bi]; const size_t n = (size_t)b.w * b.h; const int nc = prectx_nc(n); int16_t* P = p[pi];
    if (n < 4) { if (in.u8() != 0) throw std::runtime_error("ctx raw"); const uint8_t* q = in.take(n * 2); for (size_t k = 0; k < n; k++) { uint16_t v; memcpy(&v, q + 2 * k, 2); brow(P, W, b, int(k / b.w))[k % b.w] = unzz16(v); } return; }
    size_t ne = in.var(); if (ne > n) throw std::runtime_error("escapes"); thread_local std::vector<uint32_t> ex; ex.resize(ne);
    for (auto& e : ex) { e = uint32_t(in.var()); if (e + 1023u > 65535u) throw std::runtime_error("escape value"); } size_t je = 0;
    thread_local CtxDec d; thread_local std::vector<uint8_t> kc; ParCache& pc = g_pc; kc.resize(b.w + 32);
    dec_ctxsw_init(in, d, nc);
    for (int y = 0; y < b.h; y++) { int16_t* r = brow(P, W, b, y); if (g_fastctx) cls_row_fast(p, pi, W, H, bs, bi, y, nc, kc.data(), pc); else cls_row_pre(p, pi, W, bs, bi, y, nc, kc.data()); dec_ctxsw_row(d, kc.data(), b.w, r);
        if (je < ne) for (int x = 0; x < b.w; x++) if (r[x] == -512) r[x] = unzz16(uint16_t(1023 + ex[je++])); }
    if (je != ne) throw std::runtime_error("escape count");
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
// PRECTX class streams (CTXSW=0, Argon's prototype layout): per class a FSE4 stream (var count + stream)
static void enc_prectx_cs(Out& o, int16_t* const p[3], int pi, int W, const std::vector<BandIP>& bs, size_t bi, CtxBuf& cb, std::vector<uint8_t>& t) {
    const BandIP& b = bs[bi]; const size_t n = (size_t)b.w * b.h; const int nc = prectx_nc(n);
    cb.c.resize(nc); cb.kc.assign(b.w + 32, 0xff); uint16_t* ptr[16]; for (int k = 0; k < nc; k++) { if (cb.c[k].size() < n) cb.c[k].resize(n); ptr[k] = cb.c[k].data(); }
    for (int y = 0; y < b.h; y++) { const int16_t* r = brow(p[pi], W, b, y); cls_row_pre(p, pi, W, bs, bi, y, nc, cb.kc.data());
#ifdef PYR53_SIMD_WALK
        row_put_simd(cb.kc.data(), b.w, nc, ptr, r);
#else
        walk4(cb.kc.data(), b.w, nc, ptr, [&](int x, uint16_t* q) { *q = zz16(r[x]); });
#endif
    }
    for (int k = 0; k < nc; k++) { size_t m = size_t(ptr[k] - cb.c[k].data()); o.var(m); if (m) put_stream_esc(o, cb.c[k].data(), m, t); }
}
static void dec_prectx_cs(In& in, int16_t* const p[3], int pi, int W, const std::vector<BandIP>& bs, size_t bi, CtxBuf& cb) {
    const BandIP& b = bs[bi]; const size_t n = (size_t)b.w * b.h; const int nc = prectx_nc(n);
    cb.c.resize(nc); cb.kc.assign(b.w + 32, 0xff); double tf = now();
    for (int k = 0; k < nc; k++) { size_t m = in.var(); if (m > n) throw std::runtime_error("class count"); if (cb.c[k].size() < m) cb.c[k].resize(m); if (m) get_stream(in, cb.c[k].data(), m); }
    g_tf += now() - tf; const uint16_t* ptr[16]; for (int k = 0; k < nc; k++) ptr[k] = cb.c[k].data();
    for (int y = 0; y < b.h; y++) { int16_t* r = brow(p[pi], W, b, y); cls_row_pre(p, pi, W, bs, bi, y, nc, cb.kc.data());
#ifdef PYR53_SIMD_WALK
        row_get_simd(cb.kc.data(), b.w, nc, ptr, r);
#else
        walk4(cb.kc.data(), b.w, nc, ptr, [&](int x, const uint16_t* q) { r[x] = unzz16(*q); });
#endif
    }
}
#include "ll_l1e25.h"
static void enc_planes(int16_t* const p[3], int W, int H, Out& o, std::vector<uint16_t>& s, std::vector<uint8_t>& t) {
    Ctx c = levels(W, H); auto bs = bands_ip(c); if (s.size() < (size_t)W * H) s.resize((size_t)W * H);
    const bool joint = g_ctx > 0 && !g_prectx && g_ctxsw && g_ctxj;
    g_pc.pi = -1;
    for (size_t pi = 0; pi < 3; pi++) { int16_t* P = p[pi]; size_t k = 0; for (size_t bi = 0; bi < bs.size(); bi++) { const BandIP& b = bs[bi]; const bool mg = merged(bs, bi);
        if (!mg || (bi - 1) % 3 == 0) k = 0;
        g_sp = int(pi); g_sl = bi == 0 ? c.L : b.l + 1; g_sb = bi == 0 ? 0 : int((bi - 1) % 3) + 1;
        if (bi == 0 && g_lle25) { lle25::enc_ll(o, p, int(pi), W, b, t); continue; }
        if (bi == 0) { for (int y = 0; y < b.h; y++) { const int16_t* r = brow(P, W, b, y); uint16_t* d = s.data() + k; k += b.w;
                if (!y) { d[0] = zz16(r[0]); for (int x = 1; x < b.w; x++) d[x] = zz16(int16_t(r[x] - r[x - 1])); continue; }
                const int16_t* u = brow(P, W, b, y - 1); d[0] = zz16(int16_t(r[0] - u[0]));
                for (int x = 1; x < b.w; x++) d[x] = zz16(int16_t(r[x] - medf(r[x - 1], u[x], u[x - 1]))); } }
        else if (fastrice_band(b, bi)) { if (g_fastrice == 1) enc_fastrice(o, p, int(pi), W, H, bs, bi); else enc_hybrid(o, p, int(pi), W, H, bs, bi, t); continue; }
        else if (rice_band(b, bi)) { thread_local std::vector<uint8_t> kc; enc_rice(o, P, W, bs, bi, kc, t); continue; }
        else if (joint) continue;                                        // detail bands: jointly below
        else if (ctx_band(bi) && g_quadctx) { const size_t o0 = o.b.size(); enc_quadctx_sw(o, p, int(pi), W, H, bs, bi, t); if (getenv("QSTAT")) { g_qb[bs[bi].l] += double(o.b.size() - o0) + 0; g_qn[bs[bi].l] += double(bs[bi].w) * bs[bi].h; } continue; }
        else if (ctx_band(bi) && g_prectx && g_ctxsw) { enc_prectx_sw(o, p, int(pi), W, H, bs, bi, t); continue; }
        else if (ctx_band(bi) && g_prectx) { thread_local CtxBuf cb; enc_prectx_cs(o, p, int(pi), W, bs, bi, cb, t); continue; }
        else if (ctx_band(bi) && g_ctxsw) { enc_ctxsw(o, P, W, bs, bi, t); continue; }
        else if (ctx_band(bi)) { thread_local CtxBuf cb; enc_ctx(o, P, W, bs, bi, cb, t); continue; }
        else for (int y = 0; y < b.h; y++) { const int16_t* r = brow(P, W, b, y); uint16_t* d = s.data() + k; for (int x = 0; x < b.w; x++) d[x] = zz16(r[x]); k += b.w; }
        if (!mg || (bi - 1) % 3 == 2) put_stream_esc(o, s.data(), k, t); } }
    if (joint) for (size_t bi = 1; bi < bs.size(); bi++) if (!rice_band(bs[bi], bi)) enc_ctxj(o, p, W, bs, bi, t);
}
static void dec_planes(In& in, int16_t* const p[3], int W, int H, std::vector<uint16_t>& s) {
    Ctx c = levels(W, H); auto bs = bands_ip(c); if (s.size() < (size_t)W * H) s.resize((size_t)W * H);
    const bool joint = g_ctx > 0 && !g_prectx && g_ctxsw && g_ctxj;
    g_pc.pi = -1;
    for (int pi = 0; pi < 3; pi++) { int16_t* P = p[pi]; size_t k = 0; for (size_t bi = 0; bi < bs.size(); bi++) { const BandIP& b = bs[bi]; size_t n = (size_t)b.w * b.h; const bool mg = merged(bs, bi);
        if (joint && bi > 0 && !rice_band(b, bi)) continue;
        if (bi == 0 && g_lle25) { double tf = now(); lle25::dec_ll(in, p, pi, W, b); g_tf += now() - tf; continue; }
        if (fastrice_band(b, bi)) { if (g_fastrice == 1) dec_fastrice(in, p, pi, W, H, bs, bi); else dec_hybrid(in, p, pi, W, H, bs, bi); continue; }
        if (rice_band(b, bi)) { thread_local std::vector<uint8_t> kc; double tf = now(); dec_rice(in, P, W, bs, bi, kc); g_tf += now() - tf; continue; }
        if (ctx_band(bi) && g_quadctx) { dec_quadctx_sw(in, p, pi, W, H, bs, bi); continue; }
        if (ctx_band(bi) && g_prectx && g_ctxsw) { dec_prectx_sw(in, p, pi, W, H, bs, bi); continue; }
        if (ctx_band(bi) && g_prectx) { thread_local CtxBuf cb; dec_prectx_cs(in, p, pi, W, bs, bi, cb); continue; }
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
    for (auto& P : p) fwd_pyramid_ip(P.data(), W, c, wk);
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
    for (auto& P : p) inv_pyramid_ip(P.data(), W, c, wk);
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

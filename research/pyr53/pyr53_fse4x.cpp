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

// ---- coding of three transformed planes (row stride = W) into / out of a byte stream; no allocation inside
static void enc_planes(int16_t* const p[3], int W, int H, Out& o, std::vector<uint16_t>& s, std::vector<uint8_t>& t) {
    Ctx c = levels(W, H); auto bs = bands_ip(c); if (s.size() < (size_t)W * H) s.resize((size_t)W * H);
    for (size_t pi = 0; pi < 3; pi++) { int16_t* P = p[pi]; size_t k = 0; for (size_t bi = 0; bi < bs.size(); bi++) { const BandIP& b = bs[bi]; const bool mg = merged(bs, bi);
        if (!mg || (bi - 1) % 3 == 0) k = 0;
        g_sp = int(pi); g_sl = bi == 0 ? c.L : b.l + 1; g_sb = bi == 0 ? 0 : int((bi - 1) % 3) + 1;
        if (bi == 0) { for (int y = 0; y < b.h; y++) { const int16_t* r = brow(P, W, b, y); uint16_t* d = s.data() + k; k += b.w;
                if (!y) { d[0] = zz16(r[0]); for (int x = 1; x < b.w; x++) d[x] = zz16(int16_t(r[x] - r[x - 1])); continue; }
                const int16_t* u = brow(P, W, b, y - 1); d[0] = zz16(int16_t(r[0] - u[0]));
                for (int x = 1; x < b.w; x++) d[x] = zz16(int16_t(r[x] - medf(r[x - 1], u[x], u[x - 1]))); } }
        else for (int y = 0; y < b.h; y++) { const int16_t* r = brow(P, W, b, y); uint16_t* d = s.data() + k; for (int x = 0; x < b.w; x++) d[x] = zz16(r[x]); k += b.w; }
        if (!mg || (bi - 1) % 3 == 2) put_stream(o, s.data(), k, t); } }
}
static double g_tf = 0;
static void dec_planes(In& in, int16_t* const p[3], int W, int H, std::vector<uint16_t>& s) {
    Ctx c = levels(W, H); auto bs = bands_ip(c); if (s.size() < (size_t)W * H) s.resize((size_t)W * H);
    for (int pi = 0; pi < 3; pi++) { int16_t* P = p[pi]; size_t k = 0; for (size_t bi = 0; bi < bs.size(); bi++) { const BandIP& b = bs[bi]; size_t n = (size_t)b.w * b.h; const bool mg = merged(bs, bi);
        if (!mg || (bi - 1) % 3 == 0) { if (mg) n += (size_t)bs[bi + 1].w * bs[bi + 1].h + (size_t)bs[bi + 2].w * bs[bi + 2].h;
            double tf = now(); get_stream(in, s.data(), n); g_tf += now() - tf; k = 0; }
        if (bi == 0) { for (int y = 0; y < b.h; y++) { int16_t* r = brow(P, W, b, y); const uint16_t* d = s.data() + k; k += b.w;
                if (!y) { int v = unzz16(d[0]); r[0] = int16_t(v); for (int x = 1; x < b.w; x++) r[x] = int16_t(v += unzz16(d[x])); continue; }
                const int16_t* u = brow(P, W, b, y - 1); int a = r[0] = int16_t(u[0] + unzz16(d[0]));
                for (int x = 1; x < b.w; x++) r[x] = int16_t(a = medf(a, u[x], u[x - 1]) + unzz16(d[x])); } }
        else for (int y = 0; y < b.h; y++) { int16_t* r = brow(P, W, b, y); const uint16_t* d = s.data() + k; for (int x = 0; x < b.w; x++) r[x] = unzz16(d[x]); k += b.w; } } }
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

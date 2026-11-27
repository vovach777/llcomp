// pyr53_fse4.cpp - base line of the pyramid codec on the real FSE: one stream per subband plane (LL residuals after
// MED, then every HL / LH / HH of every level, per colour plane), each coded by FSE4 from plt2/hlc (Yann Collet's
// FSE NCount / normalisation / CTable from plt2/third_party/fse, 4 interleaved states, own flat u32 decode table).
// Full zigzag alphabet (u16, < 1024), no escape, no context. Transform = pyr53.cpp (RCT + 5/3 with update).
// build: see build_fse4.sh
#define PYR53_NO_MAIN
#include "pyr53.cpp"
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
// stream: 1 = constant, 0 = raw u16, 6 = FSE4 (as hlc); alphabet < 1024 (checked)
static void put_stream(Out& o, const uint16_t* s, size_t n, std::vector<uint8_t>& tmp) {
    static unsigned cnt[1024]; memset(cnt, 0, sizeof cnt); unsigned mx = 0;
    for (size_t i = 0; i < n; ++i) { if (s[i] > 1023) throw std::runtime_error("symbol > 1023"); cnt[s[i]]++; }
    for (unsigned v = 0; v < 1024; ++v) if (cnt[v]) mx = v;
    if (cnt[s[0]] == n) { o.u8(1); o.var(s[0]); return; }
    tmp.resize(n * 2 + 4096); size_t c = fse4_enc(tmp.data(), tmp.size(), s, n, mx, cnt);
    if (!c || c >= n * 2) { o.u8(0); o.raw(s, n * 2); return; }
    o.u8(6); o.var(c); o.raw(tmp.data(), c);
}
static void get_stream(In& in, uint16_t* dst, size_t n) {
    uint8_t mode = in.u8();
    if (mode == 1) { uint16_t v = uint16_t(in.var()); std::fill(dst, dst + n, v); return; }
    if (mode == 0) { memcpy(dst, in.take(n * 2), n * 2); return; }
    if (mode != 6) throw std::runtime_error("stream mode");
    size_t c = in.var(); fse4_dec(dst, n, in.take(c), c);
}

// ---- subband walk: LL (MED residuals), then levels coarse -> fine, HL, LH, HH
static inline int med3(int a, int b, int c) { return c >= std::max(a, b) ? std::min(a, b) : c <= std::min(a, b) ? std::max(a, b) : a + b - c; }
struct Band { int x0, y0, w, h; };
static std::vector<Band> bands(const Ctx& c) {
    std::vector<Band> v; v.push_back({0, 0, c.lw[c.L], c.lh[c.L]});
    for (int l = c.L; l >= 1; l--) { int w = c.lw[l - 1], h = c.lh[l - 1], cw = (w + 1) / 2, ch = (h + 1) / 2;
        v.push_back({cw, 0, w - cw, ch}); v.push_back({0, ch, cw, h - ch}); v.push_back({cw, ch, w - cw, h - ch}); }
    return v;
}
static std::vector<uint8_t> enc_base(std::vector<Plane>& pl, int W, int H, double& txf, double& tent) {
    Ctx c = levels(W, H); std::vector<int32_t> tmp; double t0 = now();
    for (auto& P : pl) for (int l = 0; l < c.L; l++) fwd2(P.data(), W, c.lw[l], c.lh[l], tmp);
    txf = now() - t0; t0 = now();
    Out o; o.raw(&W, 4); o.raw(&H, 4); std::vector<uint16_t> s; std::vector<uint8_t> t;
    auto bs = bands(c);
    for (auto& P : pl) for (size_t bi = 0; bi < bs.size(); bi++) { const Band& b = bs[bi]; s.resize((size_t)b.w * b.h); size_t k = 0;
        for (int y = 0; y < b.h; y++) for (int x = 0; x < b.w; x++) { const int32_t* p = &P[(size_t)(b.y0 + y) * W + b.x0 + x];
            int v = *p; if (bi == 0) { int a = x ? p[-1] : (y ? p[-W] : 0), bb = y ? p[-W] : a, cc = (x && y) ? p[-W - 1] : bb; v -= med3(a, bb, cc); }
            s[k++] = (uint16_t)zz(v); }
        put_stream(o, s.data(), s.size(), t); }
    tent = now() - t0; return o.b;
}
static std::vector<Plane> dec_base(const std::vector<uint8_t>& buf, double& txf, double& tent) {
    In in{buf.data(), buf.data() + buf.size()}; int W, H; memcpy(&W, in.take(4), 4); memcpy(&H, in.take(4), 4);
    Ctx c = levels(W, H); double t0 = now(); std::vector<Plane> pl(3, Plane((size_t)W * H)); std::vector<uint16_t> s; auto bs = bands(c);
    for (auto& P : pl) for (size_t bi = 0; bi < bs.size(); bi++) { const Band& b = bs[bi]; s.resize((size_t)b.w * b.h); get_stream(in, s.data(), s.size()); size_t k = 0;
        for (int y = 0; y < b.h; y++) for (int x = 0; x < b.w; x++) { int32_t* p = &P[(size_t)(b.y0 + y) * W + b.x0 + x]; int v = unzz(s[k++]);
            if (bi == 0) { int a = x ? p[-1] : (y ? p[-W] : 0), bb = y ? p[-W] : a, cc = (x && y) ? p[-W - 1] : bb; v += med3(a, bb, cc); }
            *p = v; } }
    tent = now() - t0; t0 = now(); std::vector<int32_t> tmp;
    for (auto& P : pl) for (int l = c.L - 1; l >= 0; l--) inv2(P.data(), W, c.lw[l], c.lh[l], tmp);
    txf = now() - t0; return pl;
}
int main(int argc, char** argv) {
    double tr = 0, to = 0;
    for (int a = 1; a < argc; a++) {
        FILE* fp = fopen(argv[a], "rb"); int W, H, mx; if (!fp || fscanf(fp, "P6 %d %d %d", &W, &H, &mx) != 3) continue; fgetc(fp);
        std::vector<uint8_t> rgb((size_t)W * H * 3); if (fread(rgb.data(), 1, rgb.size(), fp) != rgb.size()) return 1; fclose(fp);
        std::vector<Plane> pl(3, Plane((size_t)W * H));
        for (size_t i = 0; i < (size_t)W * H; i++) { int R = rgb[3 * i], G = rgb[3 * i + 1], B = rgb[3 * i + 2]; pl[0][i] = (R + 2 * G + B) >> 2; pl[1][i] = B - G; pl[2][i] = R - G; }
        std::vector<Plane> orig = pl; double exf, een, dxf, den;
        auto b = enc_base(pl, W, H, exf, een); auto d = dec_base(b, dxf, den);
        bool ok = true; for (int k = 0; k < 3; k++) ok &= d[k] == orig[k]; double mp = (double)W * H / 1e6;
        printf("%-40s %dx%d %9zu bytes %.3f bpp ok=%d | enc xf %.1f ent %.1f ms (%.1f MP/s) | dec ent %.1f xf %.1f ms (%.1f MP/s)\n", argv[a], W, H, b.size(), 8.0 * b.size() / (W * H), ok,
            exf * 1e3, een * 1e3, mp / (exf + een), den * 1e3, dxf * 1e3, mp / (den + dxf));
        tr += W * H * 3; to += b.size();
    }
    if (argc > 2) printf("TOTAL %.0f -> %.0f bytes, %.3f bpp\n", tr, to, 8 * to / (tr / 3));
}

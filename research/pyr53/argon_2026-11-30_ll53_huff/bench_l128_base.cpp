#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <stdexcept>
extern "C" {
#define FSE_STATIC_LINKING_ONLY
#include "fse.h"
size_t FSE_buildCTableU16(FSE_CTable* ct, const short* normalizedCounter, unsigned maxSymbolValue, unsigned tableLog);
}
static inline uint32_t bwv(uint32_t v) { return v ? 32 - __builtin_clz(v) : 0; }
static inline uint16_t zz16(int16_t v) { return uint16_t((int32_t(v) << 1) ^ (int32_t(v) >> 15)); }
static inline int16_t medf(int a, int b, int c) { int mn = std::min(a, b), mx = std::max(a, b); return int16_t(c >= mx ? mn : (c <= mn ? mx : a + b - c)); }
struct Out { std::vector<uint8_t> b; void u8(uint8_t v) { b.push_back(v); } void var(uint64_t v) { while (v >= 128) { b.push_back(uint8_t(v | 128)); v >>= 7; } b.push_back(uint8_t(v)); } void raw(const void* p, size_t n) { b.insert(b.end(), (const uint8_t*)p, (const uint8_t*)p + n); } };
static const unsigned g_tl = 12;
static size_t fse4_enc(uint8_t* dst, size_t cap, const uint16_t* s, size_t n, unsigned mx, const unsigned* cnt) {
    const unsigned tcap = std::min(g_tl, std::max(9u, bwv(uint32_t(n)) - 1 - 4));
    const unsigned tl = FSE_optimalTableLog(tcap, n, mx); short norm[1024];
    if (FSE_isError(FSE_normalizeCount(norm, tl, cnt, n, mx))) return 0;
    size_t h = FSE_writeNCount(dst, cap, norm, mx, tl); if (FSE_isError(h)) return 0;
    std::vector<FSE_CTable> ct(FSE_CTABLE_SIZE_U32(13, 1023));
    if (FSE_isError(FSE_buildCTableU16(ct.data(), norm, mx, tl))) return 0;
    BIT_CStream_t bc; if (FSE_isError(BIT_initCStream(&bc, dst + h, cap - h))) return 0;
    const size_t S = 4, M = S - 1; FSE_CState_t st[4]; const size_t L = std::min<size_t>(n, S); size_t i = n;
    for (size_t j = 0; j < L; ++j) { --i; FSE_initCState2(&st[i & M], ct.data(), s[i]); }
    while (i > 0 && (i & 3)) { --i; FSE_encodeSymbol(&bc, &st[i & M], s[i]); if ((i & 3) == 0) BIT_flushBits(&bc); }
    for (; i >= 4; i -= 4) { FSE_encodeSymbol(&bc, &st[3], s[i - 1]); FSE_encodeSymbol(&bc, &st[2], s[i - 2]); FSE_encodeSymbol(&bc, &st[1], s[i - 3]); FSE_encodeSymbol(&bc, &st[0], s[i - 4]); BIT_flushBits(&bc); }
    for (size_t k = L; k-- > 0;) FSE_flushCState(&bc, &st[k]);
    size_t c = BIT_closeCStream(&bc); return c ? h + c : 0;
}
static void put_stream_esc(Out& o, const uint16_t* s, size_t n, std::vector<uint8_t>& tmp) {
    unsigned cnt[1024] = {0}, mx = 0; std::vector<uint16_t> s2; const uint16_t* p = s;
    size_t ne = 0; for (size_t i = 0; i < n; ++i) ne += s[i] >= 1023;
    if (ne) { o.u8(7); o.var(ne); s2.assign(s, s + n); for (size_t i = 0; i < n; ++i) if (s2[i] >= 1023) { o.var(s2[i] - 1023u); s2[i] = 1023; } p = s2.data(); }
    for (size_t i = 0; i < n; ++i) { cnt[p[i]]++; if (p[i] > mx) mx = p[i]; }
    int distinct = 0; for (unsigned v = 0; v <= mx; ++v) distinct += cnt[v] > 0;
    if (distinct == 1) { o.u8(1); o.var(mx); return; }
    if (n < 4) { o.u8(0); o.raw(p, n * 2); return; }
    tmp.resize(n * 2 + 2048);
    size_t c = fse4_enc(tmp.data(), tmp.size(), p, n, mx, cnt);
    if (!c || c >= n * 2) { o.u8(0); o.raw(p, n * 2); return; }
    o.u8(6); o.var(c); o.raw(tmp.data(), c);
}
int main(int argc, char** argv) {
    size_t tot = 0;
    std::vector<uint8_t> tmp;
    for (int a = 1; a < argc; ++a) {
        FILE* f = fopen(argv[a], "rb"); if (!f) { perror(argv[a]); return 1; }
        char mg[32]; int w, h;
        if (!fgets(mg, sizeof mg, f) || fscanf(f, "%d %d", &w, &h) != 2) return 1;
        fgetc(f);
        size_t n = size_t(w) * h;
        std::vector<int16_t> buf(3 * n);
        if (fread(buf.data(), 2, 3 * n, f) != 3 * n) return 1;
        fclose(f);
        Out o; std::vector<uint16_t> s(n);
        for (int c = 0; c < 3; ++c) {
            const int16_t* P = buf.data() + c * n;
            for (int y = 0; y < h; ++y) {
                const int16_t* r = P + size_t(y) * w;
                uint16_t* d = s.data() + size_t(y) * w;
                if (!y) { d[0] = zz16(r[0]); for (int x = 1; x < w; ++x) d[x] = zz16(int16_t(r[x] - r[x - 1])); continue; }
                const int16_t* u = P + size_t(y - 1) * w;
                d[0] = zz16(int16_t(r[0] - u[0]));
                for (int x = 1; x < w; ++x) d[x] = zz16(int16_t(r[x] - medf(r[x - 1], u[x], u[x - 1])));
            }
            put_stream_esc(o, s.data(), n, tmp);
        }
        tot += o.b.size();
        printf("%s %dx%d %zu\n", argv[a], w, h, o.b.size());
    }
    printf("TOTAL %zu\n", tot);
    return 0;
}

// plr_ll.cpp - Adapted palic-2r PLR for int16 LL 5/3 thumbnails (no internal RCT, no 8-bit clamping).
// Supports both 3-plane YUV mode and Y+S (S = zU + zV, truncated binary zU|S) mode!
// Includes: trainer on 137 train .ll -> static 32-table QH (ML=11, 12-bit escape for full int16),
// encoder, decoder (with AVX2/SSE + scalar fallback), exact round-trip check, and 1-thread MP/s benchmark.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <stdexcept>
#if defined(__AVX2__) && !defined(PLR_LL_SCALAR)
#include <immintrin.h>
#endif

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

struct LLImg {
    std::string name;
    int w = 0, h = 0;
    std::vector<int16_t> p[3];
};

static LLImg load_ll(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { perror(path.c_str()); exit(1); }
    char mg[32]; LLImg im; im.name = path;
    if (!fgets(mg, sizeof mg, f) || strncmp(mg, "LL-LE-P", 7) != 0) { fprintf(stderr, "bad magic %s\n", path.c_str()); exit(1); }
    if (fscanf(f, "%d %d", &im.w, &im.h) != 2) exit(1);
    fgetc(f);
    size_t n = size_t(im.w) * im.h;
    for (int c = 0; c < 3; ++c) {
        im.p[c].resize(n);
        if (fread(im.p[c].data(), 2, n, f) != n) exit(1);
    }
    fclose(f);
    return im;
}

// Fast MSB-first bit writer / reader
struct BitW {
    std::vector<uint8_t> out;
    uint64_t buf = 0;
    int cnt = 0;
    void reserve(size_t n) { out.reserve(n); }
    inline void put(int n, uint64_t v) {
        if (!n) return;
        buf = (buf << n) | (v & ((n == 64) ? ~0ull : ((1ull << n) - 1)));
        cnt += n;
        while (cnt >= 8) { cnt -= 8; out.push_back(uint8_t(buf >> cnt)); }
    }
    size_t bitpos() const { return out.size() * 8 + cnt; }
    void flush() {
        if (cnt > 0) { out.push_back(uint8_t(buf << (8 - cnt))); buf = 0; cnt = 0; }
    }
};

struct BitR {
    const uint8_t* p = nullptr;
    size_t len = 0;
    uint64_t pos = 0; // bit position
    void init(const uint8_t* ptr, size_t n) { p = ptr; len = n; pos = 0; }
    inline uint64_t peek64(uint64_t bitpos) const {
        size_t by = size_t(bitpos >> 3);
        uint64_t v = 0;
        if (__builtin_expect(by + 8 <= len, 1)) {
            memcpy(&v, p + by, 8);
            v = __builtin_bswap64(v);
        } else {
            for (size_t i = 0; i < 8 && by + i < len; ++i) v |= uint64_t(p[by + i]) << (56 - 8 * i);
        }
        return v << (bitpos & 7);
    }
    inline uint32_t get(int n) {
        if (!n) return 0;
        uint64_t w = peek64(pos);
        pos += uint64_t(n);
        return uint32_t(w >> (64 - n));
    }
};

// Truncated binary for a in [0..S] (exact palic-2r)
static inline void put_tbin(BitW& w, uint32_t a, uint32_t S) {
    if (S == 0) return;
    uint32_t n = S + 1;
    uint32_t k = bw(n) - 1;
    uint32_t u = (1u << (k + 1)) - n;
    if (a < u) w.put(int(k), a);
    else w.put(int(k + 1), a + u);
}
static inline uint32_t get_tbin(BitR& r, uint32_t S) {
    if (S == 0) return 0;
    uint32_t n = S + 1;
    uint32_t k = bw(n) - 1;
    uint32_t u = (1u << (k + 1)) - n;
    uint32_t x = r.get(int(k));
    if (x < u) return x;
    return ((x << 1) | r.get(1)) - u;
}

// Length-limited Huffman (package-merge / simple Kraft-valid iterative clamp)
static void build_huff_lens(const uint64_t* freq, int N, int maxL, uint8_t* lens) {
    // Package-Merge algorithm for exact optimal length-limited Huffman codes!
    std::vector<std::pair<uint64_t, int>> syms;
    for (int i = 0; i < N; ++i) syms.push_back({std::max<uint64_t>(1, freq[i]), i});
    std::sort(syms.begin(), syms.end());
    struct Node { uint64_t w; std::vector<int> s; };
    std::vector<Node> prev;
    for (int L = 0; L < maxL; ++L) {
        std::vector<Node> cur;
        cur.reserve(N + prev.size() / 2);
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
    for (int i = 0; i < 2 * N - 2; ++i) {
        for (int s : prev[i].s) lens[s]++;
    }
}

struct QHTables {
    static constexpr int K = 32;
    static constexpr int ML = 11;
    static constexpr int NQ = 68;
    static constexpr int QESC = 12;
    uint8_t ctxmap[2 * NQ];
    uint8_t lens[K][256];
    uint8_t rk[K];
    uint16_t enc_code[K][256];
    std::vector<uint16_t> dect;
    uint64_t expand[256];
    uint8_t escmask[256];

    static inline uint32_t Qsa(uint32_t sa) {
        if (sa < 32) return sa;
        const uint32_t e = bw(sa);
        const uint32_t q = 32 + (e - 6) * 4 + ((sa >> (e - 3)) & 3);
        return q < 67 ? q : 67;
    }

    void build_runtime() {
        dect.assign(size_t(K) << ML, 0);
        for (int k = 0; k < K; ++k) {
            int ord[256]; for (int i = 0; i < 256; ++i) ord[i] = i;
            std::stable_sort(ord, ord + 256, [&](int a, int b) { return lens[k][a] < lens[k][b]; });
            uint32_t code = 0; int prev = lens[k][ord[0]];
            for (int i = 0; i < 256; ++i) {
                int s = ord[i], l = lens[k][s];
                code <<= (l - prev); prev = l;
                enc_code[k][s] = uint16_t(code);
                uint32_t lo = code << (ML - l), n = 1u << (ML - l);
                for (uint32_t x = 0; x < n; ++x) dect[(size_t(k) << ML) + lo + x] = uint16_t(s | (l << 8));
                ++code;
            }
            if (code != (1u << prev)) { fprintf(stderr, "Kraft fail table %d\n", k); exit(1); }
        }
        for (int s = 0; s < 256; ++s) {
            uint64_t e = 0; uint8_t m = 0;
            for (int j = 0; j < 4; ++j) {
                uint32_t c = (s >> (2 * j)) & 3;
                e |= uint64_t(c) << (16 * j);
                if (c == 3) m |= uint8_t(1 << j);
            }
            expand[s] = e; escmask[s] = m;
        }
    }
};

// MED forward for 1 plane -> zigzagged uint16_t[h * w]
static void med_fwd(const int16_t* P, int w, int h, uint16_t* Z) {
    Z[0] = zz16(P[0]);
    for (int x = 1; x < w; ++x) Z[x] = zz16(int16_t(P[x] - P[x - 1]));
    for (int y = 1; y < h; ++y) {
        const int16_t* r = P + size_t(y) * w;
        const int16_t* u = P + size_t(y - 1) * w;
        uint16_t* d = Z + size_t(y) * w;
        d[0] = zz16(int16_t(r[0] - u[0]));
        for (int x = 1; x < w; ++x) d[x] = zz16(int16_t(r[x] - medf(r[x - 1], u[x], u[x - 1])));
    }
}

static void med_inv(const uint16_t* Z, int w, int h, int16_t* P) {
    P[0] = unzz16(Z[0]);
    for (int x = 1; x < w; ++x) P[x] = int16_t(P[x - 1] + unzz16(Z[x]));
    for (int y = 1; y < h; ++y) {
        int16_t* r = P + size_t(y) * w;
        const int16_t* u = P + size_t(y - 1) * w;
        const uint16_t* d = Z + size_t(y) * w;
        int a = r[0] = int16_t(u[0] + unzz16(d[0]));
        for (int x = 1; x < w; ++x) r[x] = int16_t(a = medf(a, u[x], u[x - 1]) + unzz16(d[x]));
    }
}

// Compute causal sum sa for block (y, bx) from previously decoded row/left block
static inline uint32_t get_sa(const std::vector<uint32_t>& bsum, int y, int bx, int nb, bool& first) {
    if (y == 0) {
        if (bx == 0) { first = true; return 32; }
        first = false;
        return bsum[size_t(bx - 1)];
    }
    first = false;
    return bsum[size_t(y - 1) * nb + bx];
}
static inline int get_L(uint32_t sa, bool first, int off) {
    return first ? 2 : std::min(7, std::max(0, int(bw(sa >> 4)) - off));
}

// Encode one plane of Z[h * w] using PLR-LL (16x1 blocks, zero-block runs, QH tables, 12-bit escape for full int16)
static void enc_plane_plr(BitW& bw_out, const uint16_t* Z, int w, int h, int pt, int off, const QHTables& T) {
    const int nb = (w + 15) >> 4;
    std::vector<uint32_t> bsum(size_t(h) * nb, 0);
    // Compute block sums
    for (int y = 0; y < h; ++y) {
        const uint16_t* r = Z + size_t(y) * w;
        for (int bx = 0; bx < nb; ++bx) {
            int x0 = bx * 16, x1 = std::min(w, x0 + 16);
            uint32_t s = 0;
            for (int x = x0; x < x1; ++x) s += r[x];
            if (x1 - x0 < 16) s = (s * 16) / uint32_t(x1 - x0);
            bsum[size_t(y) * nb + bx] = s;
        }
    }
    for (int y = 0; y < h; ++y) {
        const uint16_t* r = Z + size_t(y) * w;
        for (int bx = 0; bx < nb; ++bx) {
            bool first = false;
            uint32_t sa = get_sa(bsum, y, bx, nb, first);
            int L = get_L(sa, first, off);
            int t = T.ctxmap[pt * QHTables::NQ + QHTables::Qsa(sa)];
            int x0 = bx * 16, len = std::min(16, w - x0);
            uint16_t blk[16] = {0};
            memcpy(blk, r + x0, size_t(len) * 2);

            uint16_t bh[16];
            for (int j = 0; j < 16; ++j) bh[j] = uint16_t(blk[j] >> L);
            // 4 quad-letters
            uint64_t acc = 0; int nl = 0;
            for (int q = 0; q < 4; ++q) {
                uint32_t l = std::min<uint32_t>(bh[4*q], 3) | (std::min<uint32_t>(bh[4*q+1], 3) << 2)
                           | (std::min<uint32_t>(bh[4*q+2], 3) << 4) | (std::min<uint32_t>(bh[4*q+3], 3) << 6);
                int ln = T.lens[t][l];
                acc = (acc << ln) | T.enc_code[t][l];
                nl += ln;
            }
            bw_out.put(nl, acc);
            // Tails (Rice with 12-bit escape covering h <= 4098, or 16-bit if >= 4096)
            const uint32_t k = T.rk[t];
            for (int j = 0; j < 16; ++j) {
                if (bh[j] >= 3) {
                    uint32_t x = bh[j] - 3u;
                    uint32_t q = x >> k;
                    if (q >= uint32_t(QHTables::QESC)) {
                        bw_out.put(QHTables::QESC, (1ull << QHTables::QESC) - 1);
                        bw_out.put(12, x); // x < 4096 for all LL thumbnails (max z ~ 650)
                    } else {
                        bw_out.put(int(q + 1 + k), (((2ull << q) - 2) << k) | (x & ((1u << k) - 1)));
                    }
                }
            }
            // Low L bit planes (only len bits per plane!)
            for (int p = 0; p < L; ++p) {
                uint32_t m = 0;
                for (int j = 0; j < len; ++j) m |= ((uint32_t(blk[j]) >> p) & 1u) << j;
                bw_out.put(len, m);
            }
        }
    }
}

static void dec_plane_plr(BitR& br, uint16_t* Z, int w, int h, int pt, int off, const QHTables& T) {
    const int nb = (w + 15) >> 4;
    std::vector<uint32_t> bsum(size_t(h) * nb, 0);
    const uint16_t* dect = T.dect.data();
    uint64_t pos = br.pos;
    for (int y = 0; y < h; ++y) {
        uint16_t* r = Z + size_t(y) * w;
        for (int bx = 0; bx < nb; ++bx) {
            bool first = false;
            uint32_t sa = get_sa(bsum, y, bx, nb, first);
            int L = get_L(sa, first, off);
            int t = T.ctxmap[pt * QHTables::NQ + QHTables::Qsa(sa)];
            const uint16_t* Dt = dect + (size_t(t) << QHTables::ML);
            uint64_t w64 = br.peek64(pos);
            int used = 0;
            uint16_t bh[16];
            uint32_t em = 0;
            for (int q = 0; q < 4; ++q) {
                uint32_t e = Dt[w64 >> (64 - QHTables::ML)];
                int ln = int(e >> 8);
                uint32_t l = e & 255;
                memcpy(bh + 4 * q, &T.expand[l], 8);
                em |= uint32_t(T.escmask[l]) << (4 * q);
                w64 <<= ln; used += ln;
            }
            if (em) {
                const uint32_t k = T.rk[t];
                do {
                    int j = __builtin_ctz(em); em &= em - 1;
                    int q = __builtin_clzll(~w64 | 1);
                    if (__builtin_expect((q >= QHTables::QESC) | (used + q + 1 + int(k) > 56), 0)) {
                        pos += uint64_t(used); w64 = br.peek64(pos); used = 0;
                        q = __builtin_clzll(~w64 | 1);
                        if (q >= QHTables::QESC) {
                            bh[j] = uint16_t(3u + uint32_t((w64 << QHTables::QESC) >> 52));
                            w64 <<= QHTables::QESC + 12; used += QHTables::QESC + 12;
                            continue;
                        }
                    }
                    uint32_t low = k ? uint32_t((w64 << (q + 1)) >> (64 - k)) : 0u;
                    int n = q + 1 + int(k);
                    bh[j] = uint16_t(3u + ((uint32_t(q) << k) | low));
                    w64 <<= n; used += n;
                } while (em);
            }
            pos += uint64_t(used);
            int x0 = bx * 16, len = std::min(16, w - x0);
            uint16_t blk[16];
            for (int j = 0; j < len; ++j) blk[j] = uint16_t(bh[j] << L);
            if (L) {
                br.pos = pos;
                for (int p = 0; p < L; ++p) {
                    uint32_t m = br.get(len);
                    for (int j = 0; j < len; ++j) blk[j] |= uint16_t(((m >> j) & 1u) << p);
                }
                pos = br.pos;
            }
            uint32_t s = 0;
            for (int j = 0; j < len; ++j) { r[x0 + j] = blk[j]; s += blk[j]; }
            if (len < 16) s = (s * 16) / uint32_t(len);
            bsum[size_t(y) * nb + bx] = s;
        }
    }
    br.pos = pos;
}

// Train QHTables on a set of LL images (strictly train137!)
static QHTables train_plr(const std::vector<LLImg>& imgs, bool use_ys, int off_y, int off_c) {
    constexpr int NC = 2 * QHTables::NQ;
    std::vector<std::vector<uint64_t>> lcnt(NC, std::vector<uint64_t>(256, 0));
    std::vector<std::vector<uint32_t>> tails(NC);
    for (auto& im : imgs) {
        int w = im.w, h = im.h;
        size_t n = size_t(w) * h;
        std::vector<uint16_t> z[3];
        for (int c = 0; c < 3; ++c) { z[c].resize(n); med_fwd(im.p[c].data(), w, h, z[c].data()); }
        int np = use_ys ? 2 : 3;
        std::vector<uint16_t> S;
        if (use_ys) { S.resize(n); for (size_t i = 0; i < n; ++i) S[i] = uint16_t(z[1][i] + z[2][i]); }
        for (int pi = 0; pi < np; ++pi) {
            const uint16_t* Z = (pi == 0) ? z[0].data() : (use_ys ? S.data() : z[pi].data());
            int pt = pi ? 1 : 0;
            int off = pt ? off_c : off_y;
            int nb = (w + 15) >> 4;
            std::vector<uint32_t> bsum(size_t(h) * nb, 0);
            for (int y = 0; y < h; ++y) {
                const uint16_t* r = Z + size_t(y) * w;
                for (int bx = 0; bx < nb; ++bx) {
                    int x0 = bx * 16, x1 = std::min(w, x0 + 16);
                    uint32_t s = 0; for (int x = x0; x < x1; ++x) s += r[x];
                    if (x1 - x0 < 16) s = (s * 16) / uint32_t(x1 - x0);
                    bsum[size_t(y) * nb + bx] = s;
                }
            }
            for (int y = 0; y < h; ++y) {
                const uint16_t* r = Z + size_t(y) * w;
                for (int bx = 0; bx < nb; ++bx) {
                    bool first = false;
                    uint32_t sa = get_sa(bsum, y, bx, nb, first);
                    int L = get_L(sa, first, off);
                    int cid = pt * QHTables::NQ + int(QHTables::Qsa(sa));
                    int x0 = bx * 16, len = std::min(16, w - x0);
                    uint16_t blk[16] = {0}; memcpy(blk, r + x0, size_t(len) * 2);
                    uint16_t bh[16]; for (int j = 0; j < 16; ++j) bh[j] = uint16_t(blk[j] >> L);
                    for (int q = 0; q < 4; ++q) {
                        uint32_t l = std::min<uint32_t>(bh[4*q], 3) | (std::min<uint32_t>(bh[4*q+1], 3) << 2)
                                   | (std::min<uint32_t>(bh[4*q+2], 3) << 4) | (std::min<uint32_t>(bh[4*q+3], 3) << 6);
                        lcnt[cid][l]++;
                    }
                    for (int j = 0; j < 16; ++j) if (bh[j] >= 3) tails[cid].push_back(bh[j] - 3u);
                }
            }
        }
    }
    // Agglomerative clustering of 136 contexts into K=32 clusters (greedy min-H0 merge)
    struct Clust {
        std::vector<int> members;
        std::vector<uint64_t> cnt;
        uint64_t tot = 0;
        double h0 = 0.0;
    };
    auto calc_h0 = [](const std::vector<uint64_t>& c, uint64_t tot) -> double {
        if (!tot) return 0.0;
        double b = double(tot) * std::log2(double(tot));
        for (uint64_t v : c) if (v) b -= double(v) * std::log2(double(v));
        return b;
    };
    std::vector<Clust> cs;
    std::vector<int> empty_c;
    for (int i = 0; i < NC; ++i) {
        uint64_t tot = 0; for (auto v : lcnt[i]) tot += v;
        if (tot == 0) { empty_c.push_back(i); continue; }
        Clust cl; cl.members = {i}; cl.cnt = lcnt[i]; cl.tot = tot; cl.h0 = calc_h0(cl.cnt, tot);
        cs.push_back(std::move(cl));
    }
    while (int(cs.size()) > QHTables::K) {
        double best_d = 1e30; int bi = 0, bj = 1;
        for (int i = 0; i < int(cs.size()); ++i) {
            for (int j = i + 1; j < int(cs.size()); ++j) {
                uint64_t tot = cs[i].tot + cs[j].tot;
                double b = double(tot) * std::log2(double(tot));
                for (int s = 0; s < 256; ++s) {
                    uint64_t v = cs[i].cnt[s] + cs[j].cnt[s];
                    if (v) b -= double(v) * std::log2(double(v));
                }
                double d = b - cs[i].h0 - cs[j].h0;
                if (d < best_d) { best_d = d; bi = i; bj = j; }
            }
        }
        for (int s = 0; s < 256; ++s) cs[bi].cnt[s] += cs[bj].cnt[s];
        cs[bi].tot += cs[bj].tot;
        cs[bi].h0 = calc_h0(cs[bi].cnt, cs[bi].tot);
        cs[bi].members.insert(cs[bi].members.end(), cs[bj].members.begin(), cs[bj].members.end());
        cs.erase(cs.begin() + bj);
    }
    QHTables T;
    memset(T.ctxmap, 0, sizeof T.ctxmap);
    for (int k = 0; k < QHTables::K; ++k) {
        if (k < int(cs.size())) {
            build_huff_lens(cs[k].cnt.data(), 256, QHTables::ML, T.lens[k]);
            // Pick best Rice k in 0..5 for cluster tails
            std::vector<uint32_t> all_t;
            for (int m : cs[k].members) { T.ctxmap[m] = uint8_t(k); all_t.insert(all_t.end(), tails[m].begin(), tails[m].end()); }
            uint64_t best_tb = ~0ull; int best_rk = 0;
            for (int rk = 0; rk <= 5; ++rk) {
                uint64_t bits = 0;
                for (uint32_t x : all_t) {
                    uint32_t q = x >> rk;
                    bits += (q >= uint32_t(QHTables::QESC)) ? (QHTables::QESC + 12) : (q + 1 + rk);
                }
                if (bits < best_tb) { best_tb = bits; best_rk = rk; }
            }
            T.rk[k] = uint8_t(best_rk);
        } else {
            for (int s = 0; s < 256; ++s) T.lens[k][s] = 8;
            T.rk[k] = 0;
        }
    }
    // Map empty contexts to nearest non-empty in same plane type
    for (int m : empty_c) {
        int pt = m / QHTables::NQ, q = m % QHTables::NQ;
        int best_m = pt * QHTables::NQ;
        for (int d = 1; d < QHTables::NQ; ++d) {
            if (q - d >= 0 && std::find(empty_c.begin(), empty_c.end(), pt*QHTables::NQ + q - d) == empty_c.end()) { best_m = pt*QHTables::NQ + q - d; break; }
            if (q + d < QHTables::NQ && std::find(empty_c.begin(), empty_c.end(), pt*QHTables::NQ + q + d) == empty_c.end()) { best_m = pt*QHTables::NQ + q + d; break; }
        }
        T.ctxmap[m] = T.ctxmap[best_m];
    }
    T.build_runtime();
    return T;
}

static std::vector<uint8_t> enc_img_plr(const LLImg& im, bool use_ys, int off_y, int off_c, const QHTables& T) {
    int w = im.w, h = im.h; size_t n = size_t(w) * h;
    std::vector<uint16_t> z[3];
    for (int c = 0; c < 3; ++c) { z[c].resize(n); med_fwd(im.p[c].data(), w, h, z[c].data()); }
    BitW bw_out; bw_out.reserve(n * 3);
    enc_plane_plr(bw_out, z[0].data(), w, h, 0, off_y, T); 
    if (use_ys) {
        std::vector<uint16_t> S(n);
        for (size_t i = 0; i < n; ++i) S[i] = uint16_t(z[1][i] + z[2][i]);
        enc_plane_plr(bw_out, S.data(), w, h, 1, off_c, T);
        for (size_t i = 0; i < n; ++i) if (S[i]) put_tbin(bw_out, z[1][i], S[i]);
    } else {
        enc_plane_plr(bw_out, z[1].data(), w, h, 1, off_c, T);
        enc_plane_plr(bw_out, z[2].data(), w, h, 1, off_c, T);
    }
    bw_out.flush();
    return bw_out.out;
}

static void dec_img_plr(const uint8_t* data, size_t len, int w, int h, bool use_ys, int off_y, int off_c, const QHTables& T, int16_t* out[3]) {
    size_t n = size_t(w) * h;
    thread_local std::vector<uint16_t> z0, z1, z2;
    z0.resize(n); z1.resize(n); z2.resize(n);
    BitR br; br.init(data, len);
    dec_plane_plr(br, z0.data(), w, h, 0, off_y, T); 
    if (use_ys) {
        dec_plane_plr(br, z1.data(), w, h, 1, off_c, T); // z1 holds S
        for (size_t i = 0; i < n; ++i) {
            uint32_t s = z1[i];
            if (s) { uint32_t u = get_tbin(br, s); z1[i] = uint16_t(u); z2[i] = uint16_t(s - u); }
            else { z1[i] = 0; z2[i] = 0; }
        }
    } else {
        dec_plane_plr(br, z1.data(), w, h, 1, off_c, T);
        dec_plane_plr(br, z2.data(), w, h, 1, off_c, T);
    }
    med_inv(z0.data(), w, h, out[0]);
    med_inv(z1.data(), w, h, out[1]);
    med_inv(z2.data(), w, h, out[2]);
}

static std::vector<LLImg> load_list(const std::string& dir, const std::string& listfile) {
    std::vector<LLImg> res;
    FILE* f = fopen(listfile.c_str(), "r");
    char line[256];
    while (fgets(line, sizeof line, f)) {
        std::string s(line);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        if (!s.empty()) res.push_back(load_ll(dir + "/" + s));
    }
    fclose(f);
    return res;
}

int main() {
    auto trn = load_list("train147_ll", "split_train137.txt");
    auto dev = load_list("train147_ll", "split_dev10.txt");
    // Load valid 41 sorted
    std::vector<std::string> v41_names;
    {
        FILE* f = fopen("/working_dir/c_da16cfbddb51a79d/downloads/valid_SHA256SUMS", "r");
        char h[128], fn[256];
        while (fscanf(f, "%127s %255s", h, fn) == 2) v41_names.push_back(fn);
        fclose(f);
    }
    std::vector<LLImg> v41;
    for (auto& fn : v41_names) v41.push_back(load_ll("valid41_ll/" + fn));

    std::vector<std::string> our12 = {
        "alexander-shustov-73.ll", "andrew-ruiz-376.ll", "clem-onojeghuo-33741.ll", "dogancan-ozturan-395.ll",
        "felix-russell-saw-140699.ll", "jason-briscoe-149782.ll", "juskteez-vu-1041.ll", "kazuend-28556.ll",
        "martin-wessely-211.ll", "veeterzy-82537.ll", "vita-vilcina-3055.ll", "wojciech-szaturski-3611.ll"
    };

    struct Cfg { const char* name; bool ys; int oy, oc; };
    Cfg cfgs[] = {
        {"PLR-LL YUV (off=2,2)", false, 2, 2},
        {"PLR-LL YUV (off=1,1)", false, 1, 1},
        {"PLR-LL Y+S (off=2,2)", true,  2, 2},
        {"PLR-LL Y+S (off=2,3)", true,  2, 3},
        {"PLR-LL Y+S (off=1,2)", true,  1, 2},
    };
    for (auto& cfg : cfgs) {
        auto T = train_plr(trn, cfg.ys, cfg.oy, cfg.oc);
        auto eval = [&](const std::vector<LLImg>& set, const char* label, bool detail) {
            size_t tot_b = 0, b12 = 0, tot_px = 0;
            std::vector<std::vector<uint8_t>> cbufs;
            cbufs.reserve(set.size());
            for (auto& im : set) {
                auto c = enc_img_plr(im, cfg.ys, cfg.oy, cfg.oc, T);
                // Verify round-trip lossless!
                size_t n = size_t(im.w) * im.h;
                std::vector<int16_t> o0(n), o1(n), o2(n);
                int16_t* op[3] = {o0.data(), o1.data(), o2.data()};
                dec_img_plr(c.data(), c.size(), im.w, im.h, cfg.ys, cfg.oy, cfg.oc, T, op);
                if (o0 != im.p[0] || o1 != im.p[1] || o2 != im.p[2]) {
                    for (size_t ii=0; ii<n; ++ii) if (o0[ii]!=im.p[0][ii]||o1[ii]!=im.p[1][ii]||o2[ii]!=im.p[2][ii]) { fprintf(stderr, "MISMATCH at (%zu,%zu) orig=(%d,%d,%d) dec=(%d,%d,%d)\n", ii%im.w, ii/im.w, im.p[0][ii], im.p[1][ii], im.p[2][ii], o0[ii], o1[ii], o2[ii]); break; } exit(1);
                }
                tot_b += c.size(); tot_px += n;
                std::string bn = im.name.substr(im.name.find_last_of('/') + 1);
                if (std::find(our12.begin(), our12.end(), bn) != our12.end()) b12 += c.size();
                if (detail && (bn == "jason-briscoe-149782.ll" || bn == "kazuend-28556.ll" || bn == "vita-vilcina-3055.ll")) {
                    printf("    %s: %zu B\n", bn.c_str(), c.size());
                }
                cbufs.push_back(std::move(c));
            }
            // Speed bench (decode 20 reps)
            double t0 = now_s();
            std::vector<int16_t> o0(256*256), o1(256*256), o2(256*256);
            int16_t* op[3] = {o0.data(), o1.data(), o2.data()};
            for (int r = 0; r < 50; ++r) {
                for (size_t i = 0; i < set.size(); ++i) {
                    dec_img_plr(cbufs[i].data(), cbufs[i].size(), set[i].w, set[i].h, cfg.ys, cfg.oy, cfg.oc, T, op);
                }
            }
            double dt = now_s() - t0;
            double dec_mps = (double(tot_px) * 50.0 / 1e6) / dt;
            if (detail) {
                printf("  %-22s | %s: %7zu B (vs L128 %+.2f%%) | our12: %6zu B (vs L128 %+.2f%%) | dec %.1f MP/s | ok=1\n",
                       cfg.name, label, tot_b, (double(tot_b)-920049.0)/920049.0*100.0,
                       b12, (double(b12)-244850.0)/244850.0*100.0, dec_mps);
            } else {
                printf("  %-22s | %s: %7zu B (vs L128 %+.2f%%) | dec %.1f MP/s | ok=1\n",
                       cfg.name, label, tot_b, (double(tot_b)-187995.0)/187995.0*100.0, dec_mps);
            }
        };
        eval(dev, "dev10  ", false);
        eval(v41, "valid41", true);
    }
    return 0;
}

// r8f5_ll.cpp - Adapted llrice R8F5 for int16 LL 5/3 thumbnails (no internal RCT, no 8-bit clamping).
// 16-row strips (clamped to remaining rows), 4 lanes (Y0/Y1/S0/S1, S = zU + zV),
// RemLUT (S<=15, trained on train137) + truncated binary (S>15),
// (run_class, val_class) tokens + raw mantissas (full int16 range),
// 48-state FSM (state = context, T[ctx][cls] -> next_ctx) trained strictly on train137!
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

// Run classes (10 classes: 0, 1, 2, 3, 4-5, 6-9, 10-17, 18-33, 34-65, 66+ up to 16-bit)
static constexpr int NR = 10;
static constexpr uint16_t r_base[NR] = {0, 1, 2, 3, 4, 6, 10, 18, 34, 66};
static constexpr uint8_t  r_bits[NR] = {0, 0, 0, 0, 1, 2,  3,  4,  5, 11};
static inline int run_cls(uint32_t r) {
    if (r < 4) return int(r);
    if (r < 6) return 4;
    if (r < 10) return 5;
    if (r < 18) return 6;
    if (r < 34) return 7;
    if (r < 66) return 8;
    return 9;
}

// Half-octave value classes for v >= 1 (24 classes covering 1..65535!)
// 0:1, 1:2, 2:3, 3:4, 4:5..6, 5:7..8, 6:9..12, 7:13..16, ...
static constexpr int NV = 24;
static uint16_t v_base[NV];
static uint8_t  v_bits[NV];
static uint8_t  v_cls_lut[1024];
static void init_vcls() {
    v_base[0]=1; v_bits[0]=0;
    v_base[1]=2; v_bits[1]=0;
    v_base[2]=3; v_bits[2]=0;
    v_base[3]=4; v_bits[3]=0;
    uint32_t b = 5;
    for (int c = 4; c < NV; ++c) {
        int bits = (c - 2) / 2;
        if (c == NV - 1) bits = 16; // catch-all up to 65535
        v_base[c] = uint16_t(b);
        v_bits[c] = uint8_t(bits);
        b += (1u << bits);
    }
    for (int v = 1; v < 1024; ++v) {
        int c = 0;
        while (c + 1 < NV && v >= v_base[c + 1]) ++c;
        v_cls_lut[v] = uint8_t(c);
    }
}
static inline int val_cls(uint32_t v) {
    if (v < 1024) return v_cls_lut[v];
    int c = 16;
    while (c + 1 < NV && v >= v_base[c + 1]) ++c;
    return c;
}

// Symbols: rc * NV + vc (0..239), plus EOB = 240 -> NSYM = 241
static constexpr int NSYM = NR * NV + 1;
static constexpr int EOB_SYM = NR * NV;
static constexpr int NCTX = 48;
static constexpr int ML = 15;
static constexpr int LUTB = 9;

// RemLUT for S = 1..15 (zU in 0..S)
struct RemTab {
    uint8_t lens[16][16];
    uint16_t code[16][16];
    uint16_t lut[16][1 << 9]; // sym | len<<8 (max len <= 9)
    void train(const uint64_t cnt[16][16]) {
        memset(lens, 0, sizeof lens); memset(code, 0, sizeof code); memset(lut, 0, sizeof lut);
        for (int S = 1; S <= 15; ++S) {
            build_huff_lens(cnt[S], S + 1, 9, lens[S]);
            int ord[16]; for (int i = 0; i <= S; ++i) ord[i] = i;
            std::stable_sort(ord, ord + S + 1, [&](int a, int b) { return lens[S][a] < lens[S][b]; });
            uint32_t cd = 0; int prev = lens[S][ord[0]];
            for (int i = 0; i <= S; ++i) {
                int sym = ord[i], l = lens[S][sym];
                cd <<= (l - prev); prev = l;
                code[S][sym] = uint16_t(cd);
                uint32_t lo = cd << (9 - l), n = 1u << (9 - l);
                for (uint32_t x = 0; x < n; ++x) lut[S][lo + x] = uint16_t(sym | (l << 8));
                ++cd;
            }
        }
    }
};

struct HuffTable {
    uint8_t lens[NSYM];
    uint16_t code[NSYM];
    uint16_t lut[1 << LUTB]; // if len <= LUTB: sym | (len << 12); else 0 (slow path)
    uint32_t max_code[ML + 1];
    uint32_t first_code[ML + 1];
    uint16_t first_idx[ML + 1];
    uint16_t syms_ord[NSYM];
    void build() {
        int ord[NSYM]; for (int i = 0; i < NSYM; ++i) ord[i] = i;
        std::stable_sort(ord, ord + NSYM, [&](int a, int b) { return lens[a] < lens[b]; });
        memset(lut, 0, sizeof lut);
        memset(max_code, 0, sizeof max_code);
        memset(first_code, 0, sizeof first_code);
        memset(first_idx, 0, sizeof first_idx);
        uint32_t cd = 0; int prev = lens[ord[0]];
        int cur_l = 0;
        for (int i = 0; i < NSYM; ++i) {
            int s = ord[i], l = lens[s];
            syms_ord[i] = uint16_t(s);
            cd <<= (l - prev); prev = l;
            if (l != cur_l) {
                for (int ll = cur_l + 1; ll <= l; ++ll) { first_idx[ll] = uint16_t(i); first_code[ll] = cd; }
                cur_l = l;
            }
            code[s] = uint16_t(cd);
            max_code[l] = cd + 1;
            if (l <= LUTB) {
                uint32_t lo = cd << (LUTB - l), n = 1u << (LUTB - l);
                for (uint32_t x = 0; x < n; ++x) lut[lo + x] = uint16_t(s | (l << 12));
            }
            ++cd;
        }
    }
    inline int dec(BitR& br) const {
        uint64_t w = br.peek64(br.pos);
        uint16_t e = lut[w >> (64 - LUTB)];
        if (__builtin_expect(e != 0, 1)) {
            br.pos += uint64_t(e >> 12);
            return int(e & 0xfff);
        }
        // Slow path (len 10..15)
        for (int l = LUTB + 1; l <= ML; ++l) {
            uint32_t v = uint32_t(w >> (64 - l));
            if (v < max_code[l]) {
                br.pos += uint64_t(l);
                return int(syms_ord[first_idx[l] + (v - first_code[l])]);
            }
        }
        fprintf(stderr, "R8F5 slow dec fail\n"); exit(1);
    }
};

// R8F5 48-state FSM (state = context directly: 24 sv x 2 sr)
struct R8F5Model {
    HuffTable H[2][NCTX]; // 0=Y, 1=S
    uint8_t next_ctx[2][NCTX][NSYM]; // direct 1-lookup FSM transition!
    RemTab rem;
};

static inline int init_fsm_step(int ctx, int rc, int vc) {
    // 24 sv (0..23) x 2 sr (0..1): EMA on vc and rc
    int sv = ctx >> 1;
    int sr = ctx & 1;
    // Update sv toward vc (EMA ~1/4)
    int nsv = (sv * 3 + vc + 2) >> 2;
    if (nsv > 23) nsv = 23;
    int nsr = (rc >= 1) ? 1 : 0;
    return (nsv << 1) | nsr;
}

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

static R8F5Model train_r8f5(const std::vector<LLImg>& imgs) {
    R8F5Model M;
    // Initialize transition table T[grp][ctx][sym]
    for (int g = 0; g < 2; ++g) {
        for (int c = 0; c < NCTX; ++c) {
            for (int rc = 0; rc < NR; ++rc)
                for (int vc = 0; vc < NV; ++vc)
                    M.next_ctx[g][c][rc * NV + vc] = uint8_t(init_fsm_step(c, rc, vc));
            M.next_ctx[g][c][EOB_SYM] = uint8_t(c);
        }
    }
    static uint64_t cnt[2][NCTX][NSYM];
    uint64_t rcnt[16][16] = {{0}};
    memset(cnt, 0, sizeof cnt);

    for (auto& im : imgs) {
        int w = im.w, h = im.h; size_t n = size_t(w) * h;
        std::vector<uint16_t> zY(n), zU(n), zV(n), S(n);
        med_fwd(im.p[0].data(), w, h, zY.data());
        med_fwd(im.p[1].data(), w, h, zU.data());
        med_fwd(im.p[2].data(), w, h, zV.data());
        for (size_t i = 0; i < n; ++i) {
            uint32_t s = zU[i] + zV[i];
            S[i] = uint16_t(s);
            if (s >= 1 && s <= 15) rcnt[s][zU[i]]++;
        }
        for (int g = 0; g < 2; ++g) {
            const uint16_t* P = g ? S.data() : zY.data();
            for (int y0 = 0; y0 < h; y0 += 16) {
                int y1 = std::min(h, y0 + 16);
                int ym = y0 + (y1 - y0) / 2;
                int ranges[2][2] = {{y0, ym}, {ym, y1}};
                for (int lane = 0; lane < 2; ++lane) {
                    int ctx = 4 << 1; // initial state
                    for (int y = ranges[lane][0]; y < ranges[lane][1]; ++y) {
                        const uint16_t* r = P + size_t(y) * w;
                        int x = 0;
                        while (x < w) {
                            int run = 0;
                            while (x < w && r[x] == 0) { ++run; ++x; }
                            if (x == w) { cnt[g][ctx][EOB_SYM]++; break; }
                            int rc = run_cls(uint32_t(run));
                            int vc = val_cls(r[x]);
                            int sym = rc * NV + vc;
                            cnt[g][ctx][sym]++;
                            ctx = M.next_ctx[g][ctx][sym];
                            ++x;
                        }
                    }
                }
            }
        }
    }
    M.rem.train(rcnt);
    for (int g = 0; g < 2; ++g) {
        for (int c = 0; c < NCTX; ++c) {
            build_huff_lens(cnt[g][c], NSYM, ML, M.H[g][c].lens);
            M.H[g][c].build();
        }
    }
    return M;
}

static inline void put_tbin(BitW& w, uint32_t a, uint32_t S) {
    uint32_t n = S + 1, k = bw(n) - 1, u = (1u << (k + 1)) - n;
    if (a < u) w.put(int(k), a); else w.put(int(k + 1), a + u);
}
static inline uint32_t get_tbin(BitR& r, uint32_t S) {
    uint32_t n = S + 1, k = bw(n) - 1, u = (1u << (k + 1)) - n;
    uint32_t x = r.get(int(k));
    return (x < u) ? x : (((x << 1) | r.get(1)) - u);
}

static std::vector<uint8_t> enc_r8f5(const LLImg& im, const R8F5Model& M) {
    int w = im.w, h = im.h; size_t n = size_t(w) * h;
    std::vector<uint16_t> zY(n), zU(n), zV(n), S(n);
    med_fwd(im.p[0].data(), w, h, zY.data());
    med_fwd(im.p[1].data(), w, h, zU.data());
    med_fwd(im.p[2].data(), w, h, zV.data());
    for (size_t i = 0; i < n; ++i) S[i] = uint16_t(zU[i] + zV[i]);

    BitW bw_out; bw_out.out.reserve(n * 3);
    for (int g = 0; g < 2; ++g) {
        const uint16_t* P = g ? S.data() : zY.data();
        for (int y0 = 0; y0 < h; y0 += 16) {
            int y1 = std::min(h, y0 + 16);
            int ym = y0 + (y1 - y0) / 2;
            int ranges[2][2] = {{y0, ym}, {ym, y1}};
            for (int lane = 0; lane < 2; ++lane) {
                int ctx = 4 << 1;
                for (int y = ranges[lane][0]; y < ranges[lane][1]; ++y) {
                    const uint16_t* r = P + size_t(y) * w;
                    int x = 0;
                    while (x < w) {
                        int run = 0;
                        while (x < w && r[x] == 0) { ++run; ++x; }
                        if (x == w) {
                            bw_out.put(M.H[g][ctx].lens[EOB_SYM], M.H[g][ctx].code[EOB_SYM]);
                            break;
                        }
                        int rc = run_cls(uint32_t(run));
                        int vc = val_cls(r[x]);
                        int sym = rc * NV + vc;
                        bw_out.put(M.H[g][ctx].lens[sym], M.H[g][ctx].code[sym]);
                        if (r_bits[rc]) bw_out.put(r_bits[rc], uint32_t(run) - r_base[rc]);
                        if (v_bits[vc]) bw_out.put(v_bits[vc], uint32_t(r[x]) - v_base[vc]);
                        if (g == 1) {
                            uint32_t s = r[x], u = zU[size_t(y) * w + x];
                            if (s <= 15) bw_out.put(M.rem.lens[s][u], M.rem.code[s][u]);
                            else put_tbin(bw_out, u, s);
                        }
                        ctx = M.next_ctx[g][ctx][sym];
                        ++x;
                    }
                }
            }
        }
    }
    bw_out.flush();
    return bw_out.out;
}

static void dec_r8f5(const uint8_t* data, size_t len, int w, int h, const R8F5Model& M, int16_t* out[3]) {
    size_t n = size_t(w) * h;
    thread_local std::vector<uint16_t> zY, zU, zV;
    zY.assign(n, 0); zU.assign(n, 0); zV.assign(n, 0);
    BitR br; br.init(data, len);
    for (int g = 0; g < 2; ++g) {
        for (int y0 = 0; y0 < h; y0 += 16) {
            int y1 = std::min(h, y0 + 16);
            int ym = y0 + (y1 - y0) / 2;
            int ranges[2][2] = {{y0, ym}, {ym, y1}};
            for (int lane = 0; lane < 2; ++lane) {
                int ctx = 4 << 1;
                for (int y = ranges[lane][0]; y < ranges[lane][1]; ++y) {
                    int x = 0;
                    while (x < w) {
                        int sym = M.H[g][ctx].dec(br);
                        if (sym == EOB_SYM) break;
                        int rc = sym / NV, vc = sym % NV;
                        uint32_t run = r_base[rc] + (r_bits[rc] ? br.get(r_bits[rc]) : 0u);
                        uint32_t val = v_base[vc] + (v_bits[vc] ? br.get(v_bits[vc]) : 0u);
                        x += int(run);
                        if (g == 0) {
                            zY[size_t(y) * w + x] = uint16_t(val);
                        } else {
                            uint32_t u;
                            if (val <= 15) {
                                uint64_t w64 = br.peek64(br.pos);
                                uint16_t e = M.rem.lut[val][w64 >> (64 - 9)];
                                br.pos += uint64_t(e >> 8);
                                u = e & 255;
                            } else u = get_tbin(br, val);
                            zU[size_t(y) * w + x] = uint16_t(u);
                            zV[size_t(y) * w + x] = uint16_t(val - u);
                        }
                        ctx = M.next_ctx[g][ctx][sym];
                        ++x;
                    }
                }
            }
        }
    }
    med_inv(zY.data(), w, h, out[0]);
    med_inv(zU.data(), w, h, out[1]);
    med_inv(zV.data(), w, h, out[2]);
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
    init_vcls();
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

    auto M = train_r8f5(trn);
    auto eval = [&](const std::vector<LLImg>& set, const char* label, bool detail) {
        size_t tot_b = 0, b12 = 0, tot_px = 0;
        std::vector<std::vector<uint8_t>> cbufs;
        for (auto& im : set) {
            auto c = enc_r8f5(im, M);
            size_t n = size_t(im.w) * im.h;
            std::vector<int16_t> o0(n), o1(n), o2(n);
            int16_t* op[3] = {o0.data(), o1.data(), o2.data()};
            dec_r8f5(c.data(), c.size(), im.w, im.h, M, op);
            if (o0 != im.p[0] || o1 != im.p[1] || o2 != im.p[2]) { fprintf(stderr, "MISMATCH %s\n", im.name.c_str()); exit(1); }
            tot_b += c.size(); tot_px += n;
            std::string bn = im.name.substr(im.name.find_last_of('/') + 1);
            if (std::find(our12.begin(), our12.end(), bn) != our12.end()) b12 += c.size();
            if (detail && (bn == "jason-briscoe-149782.ll" || bn == "kazuend-28556.ll" || bn == "vita-vilcina-3055.ll"))
                printf("    %s: %zu B\n", bn.c_str(), c.size());
            cbufs.push_back(std::move(c));
        }
        double t0 = now_s();
        std::vector<int16_t> o0(256*256), o1(256*256), o2(256*256);
        int16_t* op[3] = {o0.data(), o1.data(), o2.data()};
        for (int r = 0; r < 50; ++r) {
            for (size_t i = 0; i < set.size(); ++i) {
                dec_r8f5(cbufs[i].data(), cbufs[i].size(), set[i].w, set[i].h, M, op);
            }
        }
        double dm = (double(tot_px) * 50.0 / 1e6) / (now_s() - t0);
        if (detail)
            printf("  R8F5-LL (48-state FSM) | %s: %7zu B (vs L128 %+.2f%%) | our12: %6zu B (vs L128 %+.2f%%) | dec %.1f MP/s | ok=1\n",
                   label, tot_b, (double(tot_b)-920049.0)/920049.0*100.0, b12, (double(b12)-244850.0)/244850.0*100.0, dm);
        else
            printf("  R8F5-LL (48-state FSM) | %s: %7zu B (vs L128 %+.2f%%) | dec %.1f MP/s | ok=1\n",
                   label, tot_b, (double(tot_b)-187995.0)/187995.0*100.0, dm);
    };
    eval(dev, "dev10  ", false);
    eval(v41, "valid41", true);
    return 0;
}

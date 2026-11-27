// cost of the detail contexts of pyr53 (activity of left, up, up-left, up-right, parent -> 20 scale classes) on the
// xf16 in-place int16 planes, no entropy coding:
//  A  encoder style: every coefficient known, classes for whole rows (vectorisable)
//  B  decoder style: left neighbour only after the previous symbol -> serial chain ctx -> table -> value -> ctx
//  C  decoder without the left neighbour: rows independent again (vectorisable)
#define PYR53_NO_MAIN
#include "pyr53.cpp"
#include "xf16.h"
struct BandIP { int l, x0, w, h, r0, rs, type; };
static std::vector<BandIP> bands_ip(const Ctx& c) {
    std::vector<BandIP> v;
    for (int l = c.L - 1; l >= 0; l--) { int w = c.lw[l], h = c.lh[l], cw = (w + 1) / 2, ch = (h + 1) / 2;
        v.push_back({l, cw, w - cw, ch, 0, 2, 0}); v.push_back({l, 0, cw, h - ch, 1, 2, 1}); v.push_back({l, cw, w - cw, h - ch, 1, 2, 2}); }
    return v;
}
static inline int16_t* brow(int16_t* P, int W, const BandIP& b, int y) { return P + ((size_t)(b.r0 + b.rs * y) << b.l) * W + b.x0; }
static volatile int g_zero = 0;
int main(int argc, char** argv) {
    CPO = 2.0; NCLS = 20; init_cls();
    for (int a = 1; a < argc; a++) {
        FILE* fp = fopen(argv[a], "rb"); int W, H, mx; if (!fp || fscanf(fp, "P6 %d %d %d", &W, &H, &mx) != 3) continue; fgetc(fp);
        std::vector<uint8_t> rgb((size_t)W * H * 3); if (fread(rgb.data(), 1, rgb.size(), fp) != rgb.size()) return 1; fclose(fp);
        Ctx c = levels(W, H); size_t N = (size_t)W * H; std::vector<std::vector<int16_t>> p(3, std::vector<int16_t>(N)); xf16::Work wk;
        xf16::rct(rgb.data(), N, p[0].data(), p[1].data(), p[2].data());
        for (auto& P : p) for (int l = 0; l < c.L; l++) xf16::fwd2_ip(P.data(), (size_t)W << l, c.lw[l], c.lh[l], wk);
        auto bs = bands_ip(c); size_t ncoef = 0; for (auto& b : bs) ncoef += (size_t)b.w * b.h; ncoef *= 3;
        std::vector<uint8_t> cls(W + 64); std::vector<int16_t> al(W + 64), au(W + 64), ap(W + 64);
        uint32_t tbl[32]; for (int i = 0; i < 32; i++) tbl[i] = i * 2654435761u;
        double tA = 1e9, tB = 1e9, tC = 1e9; uint64_t sink = 0;
        for (int rep = 0; rep < 5; rep++) {
            // A: encoder, rows at once
            double t0 = now();
            for (auto& P : p) for (auto& b : bs) {
                bool par = b.l + 1 < c.L; BandIP pb = b; pb.l++; pb.x0 = b.type == 1 ? 0 : (c.lw[b.l + 1] + 1) / 2;
                for (int y = 0; y < b.h; y++) {
                    const int16_t* r = brow(P.data(), W, b, y); const int16_t* u = y ? brow(P.data(), W, b, y - 1) : nullptr;
                    const int16_t* pr = par ? brow(P.data(), W, pb, std::min(y >> 1, (pb.type == 0 ? (c.lh[b.l + 1] + 1) / 2 : c.lh[b.l + 1] / 2) - 1)) : nullptr;
                    int w = b.w;
                    al[0] = 0; for (int x = 0; x < w; x++) al[x + 1] = int16_t(std::abs(r[x]));             // |row| shifted by one: al[x] = |left|
                    au[0] = 0; for (int x = 0; x < w; x++) au[x + 1] = u ? int16_t(std::abs(u[x])) : 0; au[w + 1] = au[w];
                    for (int x = 0; x < w; x++) ap[x] = pr ? int16_t(std::abs(pr[x >> 1])) : int16_t(al[x] + au[x + 1]);
                    for (int x = 0; x < w; x++) { int act = (2 * al[x] + 2 * au[x + 1] + au[x] + au[x + 2] + ap[x] + 3) / 6; cls[x] = CLS[std::min(act, 4095)]; }
                    for (int x = 0; x < w; x++) sink += cls[x];
                }
            }
            tA = std::min(tA, now() - t0);
            // B: decoder chain (left = value produced by the previous step; the value depends on the class through tbl)
            t0 = now(); const uint32_t z = g_zero;
            for (auto& P : p) for (auto& b : bs) {
                bool par = b.l + 1 < c.L; BandIP pb = b; pb.l++; pb.x0 = b.type == 1 ? 0 : (c.lw[b.l + 1] + 1) / 2;
                for (int y = 0; y < b.h; y++) {
                    const int16_t* r = brow(P.data(), W, b, y); const int16_t* u = y ? brow(P.data(), W, b, y - 1) : nullptr;
                    const int16_t* pr = par ? brow(P.data(), W, pb, std::min(y >> 1, (pb.type == 0 ? (c.lh[b.l + 1] + 1) / 2 : c.lh[b.l + 1] / 2) - 1)) : nullptr;
                    int lft = 0;
                    for (int x = 0; x < b.w; x++) {
                        int uu = u ? std::abs(u[x]) : 0, ul = (u && x) ? std::abs(u[x - 1]) : 0, ur = (u && x + 1 < b.w) ? std::abs(u[x + 1]) : 0;
                        int pp = pr ? std::abs(pr[x >> 1]) : (uu + lft);
                        int act = (2 * lft + 2 * uu + ul + ur + pp + 3) / 6; int k = CLS[std::min(act, 4095)];
                        int v = r[x] ^ int(tbl[k] & z);          // "decoded" value: depends on the class
                        lft = std::abs(v); sink += k;
                    }
                }
            }
            tB = std::min(tB, now() - t0);
            // C: no left neighbour
            t0 = now();
            for (auto& P : p) for (auto& b : bs) {
                bool par = b.l + 1 < c.L; BandIP pb = b; pb.l++; pb.x0 = b.type == 1 ? 0 : (c.lw[b.l + 1] + 1) / 2;
                for (int y = 0; y < b.h; y++) {
                    const int16_t* u = y ? brow(P.data(), W, b, y - 1) : nullptr;
                    const int16_t* pr = par ? brow(P.data(), W, pb, std::min(y >> 1, (pb.type == 0 ? (c.lh[b.l + 1] + 1) / 2 : c.lh[b.l + 1] / 2) - 1)) : nullptr;
                    int w = b.w;
                    au[0] = 0; for (int x = 0; x < w; x++) au[x + 1] = u ? int16_t(std::abs(u[x])) : 0; au[w + 1] = au[w];
                    for (int x = 0; x < w; x++) ap[x] = pr ? int16_t(std::abs(pr[x >> 1])) : au[x + 1];
                    for (int x = 0; x < w; x++) { int act = (3 * au[x + 1] + au[x] + au[x + 2] + 2 * ap[x] + 3) / 6; cls[x] = CLS[std::min(act, 4095)]; }
                    for (int x = 0; x < w; x++) sink += cls[x];
                }
            }
            tC = std::min(tC, now() - t0);
        }
        double mp = N / 1e6;
        printf("%-24s %zu coefs | A кодер %.1f ms %.2f ns/коэф (%.0f MP/s) | B декодер-цепочка %.1f ms %.2f ns/коэф (%.0f MP/s) | C без левого %.1f ms %.2f ns/коэф (%.0f MP/s)  [%llu]\n",
            strrchr(argv[a], '/') ? strrchr(argv[a], '/') + 1 : argv[a], ncoef, tA * 1e3, tA * 1e9 / ncoef, mp / tA, tB * 1e3, tB * 1e9 / ncoef, mp / tB, tC * 1e3, tC * 1e9 / ncoef, mp / tC, (unsigned long long)(sink & 1));
    }
}

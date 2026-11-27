// pyr53_tiles.cpp - the FSE4 base line of pyr53_fse4x.cpp on 288x288 tiles (TS env, default 288).
// MODE=1 (default): independent tiles. Each tile is its own image: RCT + 5/3 pyramid (levels until the short side
//   is <= 64, so 3 levels for a full 288 tile) + one FSE4 stream per subband plane of the tile (pyr53_fse4x).
//   Edge tiles are smaller. File: var W, var H, var TS, then per tile: var size + payload.
// MODE=2: one whole-image transform (as pyr53_fse4x); only the entropy is tiled: a tile of TS x TS pixels owns the
//   region (TS >> (l+1))^2 of every subband of level l, and every (tile, subband, plane) region gets its own FSE4
//   stream. Levels whose region side is below MINR (default 32), and LL, stay one stream per band.
// MODE=3: whole-image transform, every detail subband cut into TS x TS tiles in its own coordinates (same TS for all
//   levels; a band smaller than TS is one stream), one FSE4 stream per (band tile, plane). LL is one stream.
// build: OUT=pyr53_tiles SRC=pyr53_tiles.cpp sh build_fse4.sh
#define PYR53X_NO_MAIN
#include "pyr53_fse4x.cpp"
#include <cstdlib>

static int envi(const char* n, int d) { const char* v = getenv(n); return v ? atoi(v) : d; }
static int g_ts = envi("TS", 288), g_mode = envi("MODE", 1), g_minr = envi("MINR", 32);

// ---- MODE 1: independent tiles
static std::vector<uint8_t> enc_t1(const uint8_t* rgb, int W, int H, double& txf, double& tent) {
    Out o; o.var(W); o.var(H); o.var(g_ts); txf = tent = 0; std::vector<uint8_t> tile;
    for (int y0 = 0; y0 < H; y0 += g_ts) for (int x0 = 0; x0 < W; x0 += g_ts) {
        int w = std::min(g_ts, W - x0), h = std::min(g_ts, H - y0); tile.resize((size_t)w * h * 3);
        for (int y = 0; y < h; y++) memcpy(&tile[(size_t)y * w * 3], rgb + ((size_t)(y0 + y) * W + x0) * 3, (size_t)w * 3);
        double a, b; auto t = enc_ip(tile.data(), w, h, a, b); txf += a; tent += b;
        o.var(t.size() - 8); o.raw(t.data() + 8, t.size() - 8); }   // W, H of the tile are implied
    return o.b;
}
static std::vector<uint8_t> dec_t1(const std::vector<uint8_t>& buf, double& txf, double& tent) {
    In in{buf.data(), buf.data() + buf.size()}; int W = int(in.var()), H = int(in.var()), ts = int(in.var());
    std::vector<uint8_t> rgb((size_t)W * H * 3), t; txf = tent = 0; double tf = 0;
    for (int y0 = 0; y0 < H; y0 += ts) for (int x0 = 0; x0 < W; x0 += ts) {
        int w = std::min(ts, W - x0), h = std::min(ts, H - y0); size_t n = in.var(); const uint8_t* p = in.take(n);
        t.resize(8 + n); memcpy(&t[0], &w, 4); memcpy(&t[4], &h, 4); memcpy(&t[8], p, n);
        double a, b; auto d = dec_ip(t, a, b); txf += a; tent += b; tf += g_tf;
        for (int y = 0; y < h; y++) memcpy(rgb.data() + ((size_t)(y0 + y) * W + x0) * 3, &d[(size_t)y * w * 3], (size_t)w * 3); }
    g_tf = tf; return rgb;
}

// ---- MODE 2: whole-image transform, tiled entropy regions
template <class F> static void regions(const Ctx& c, const BandIP& b, size_t bi, F f) {   // f(x0, y0, w, h) per region
    int R = bi == 0 ? 0 : g_mode == 3 ? g_ts : g_ts >> (b.l + 1);
    if (R < g_minr) { f(0, 0, b.w, b.h); return; }
    for (int y0 = 0; y0 < b.h; y0 += R) for (int x0 = 0; x0 < b.w; x0 += R) f(x0, y0, std::min(R, b.w - x0), std::min(R, b.h - y0));
}
static std::vector<uint8_t> enc_t2(const uint8_t* rgb, int W, int H, double& txf, double& tent) {
    Ctx c = levels(W, H); size_t N = (size_t)W * H; std::vector<std::vector<int16_t>> p(3, std::vector<int16_t>(N)); xf16::Work wk;
    double t0 = now(); xf16::rct(rgb, N, p[0].data(), p[1].data(), p[2].data());
    for (auto& P : p) for (int l = 0; l < c.L; l++) xf16::fwd2_ip(P.data(), (size_t)W << l, c.lw[l], c.lh[l], wk);
    txf = now() - t0; t0 = now();
    Out o; o.var(W); o.var(H); o.var(g_mode); o.var(g_ts); o.var(g_minr); std::vector<uint16_t> s(N); std::vector<uint8_t> t; auto bs = bands_ip(c);
    for (auto& P : p) for (size_t bi = 0; bi < bs.size(); bi++) { const BandIP& b = bs[bi];
        regions(c, b, bi, [&](int x0, int y0, int w, int h) { size_t k = 0;
            for (int y = y0; y < y0 + h; y++) { const int16_t* r = brow(P.data(), W, b, y);
                if (bi == 0) { const int16_t* u = y ? brow(P.data(), W, b, y - 1) : nullptr;
                    for (int x = 0; x < w; x++) { int a = x ? r[x - 1] : (u ? u[x] : 0), bb = u ? u[x] : a, cc = (x && u) ? u[x - 1] : bb; s[k++] = (uint16_t)zz(r[x] - med3(a, bb, cc)); } }
                else { for (int x = 0; x < w; x++) s[k + x] = zz16(r[x0 + x]); k += w; } }
            put_stream(o, s.data(), k, t); }); }
    tent = now() - t0; return o.b;
}
static std::vector<uint8_t> dec_t2(const std::vector<uint8_t>& buf, double& txf, double& tent) {
    In in{buf.data(), buf.data() + buf.size()}; int W = int(in.var()), H = int(in.var()); g_mode = int(in.var()); g_ts = int(in.var()); g_minr = int(in.var());
    Ctx c = levels(W, H); size_t N = (size_t)W * H; std::vector<std::vector<int16_t>> p(3, std::vector<int16_t>(N)); xf16::Work wk;
    double t0 = now(); std::vector<uint16_t> s(N); auto bs = bands_ip(c); g_tf = 0;
    for (auto& P : p) for (size_t bi = 0; bi < bs.size(); bi++) { const BandIP& b = bs[bi];
        regions(c, b, bi, [&](int x0, int y0, int w, int h) { double tf = now(); get_stream(in, s.data(), (size_t)w * h); g_tf += now() - tf; size_t k = 0;
            for (int y = y0; y < y0 + h; y++) { int16_t* r = brow(P.data(), W, b, y);
                if (bi == 0) { const int16_t* u = y ? brow(P.data(), W, b, y - 1) : nullptr;
                    for (int x = 0; x < w; x++) { int a = x ? r[x - 1] : (u ? u[x] : 0), bb = u ? u[x] : a, cc = (x && u) ? u[x - 1] : bb; r[x] = int16_t(unzz(s[k++]) + med3(a, bb, cc)); } }
                else { for (int x = 0; x < w; x++) r[x0 + x] = unzz16(s[k + x]); k += w; } } }); }
    tent = now() - t0; t0 = now();
    for (auto& P : p) for (int l = c.L - 1; l >= 0; l--) xf16::inv2_ip(P.data(), (size_t)W << l, c.lw[l], c.lh[l], wk);
    std::vector<uint8_t> rgb(N * 3); xf16::irct(p[0].data(), p[1].data(), p[2].data(), N, rgb.data());
    txf = now() - t0; return rgb;
}

// STAT=1: per (level, band, Y/chroma) totals over all files, printed at the end (one encode per file)
struct St { double n = 0, bytes = 0, hdr = 0, ent = 0, streams = 0; };
static St g_st[8][4][2];
static void stat_cb(int p, int l, int b, size_t n, size_t bytes, size_t hdr, double ent) { St& s = g_st[l][b][p > 0]; s.n += n; s.bytes += bytes; s.hdr += hdr; s.ent += ent; s.streams += 1; }
int main(int argc, char** argv) {
    double tr = 0, to = 0; int reps = envi("REPS", 3); if (envi("STAT", 0)) { g_stat = stat_cb; reps = 1; }
    for (int a = 1; a < argc; a++) {
        FILE* fp = fopen(argv[a], "rb"); int W, H, mx; if (!fp || fscanf(fp, "P6 %d %d %d", &W, &H, &mx) != 3) continue; fgetc(fp);
        std::vector<uint8_t> rgb((size_t)W * H * 3); if (fread(rgb.data(), 1, rgb.size(), fp) != rgb.size()) return 1; fclose(fp);
        double exf = 1e9, een = 1e9, dxf = 1e9, den = 1e9, tf = 1e9; std::vector<uint8_t> b, d;
        for (int r = 0; r < reps; r++) { double a1, a2, a3, a4;
            if (g_mode >= 2) { b = enc_t2(rgb.data(), W, H, a1, a2); d = dec_t2(b, a3, a4); } else { b = enc_t1(rgb.data(), W, H, a1, a2); d = dec_t1(b, a3, a4); }
            exf = std::min(exf, a1); een = std::min(een, a2); dxf = std::min(dxf, a3); den = std::min(den, a4); tf = std::min(tf, g_tf); }
        double mp = (double)W * H / 1e6;
        printf("%-24s %dx%d %9zu bytes %.3f bpp ok=%d | enc xf %.1f + ent %.1f ms = %.0f MP/s | dec ent %.1f (fse4 %.1f) + xf %.1f ms = %.0f MP/s\n", strrchr(argv[a], '/') ? strrchr(argv[a], '/') + 1 : argv[a], W, H, b.size(), 8.0 * b.size() / (W * H), d == rgb,
            exf * 1e3, een * 1e3, mp / (exf + een), den * 1e3, tf * 1e3, dxf * 1e3, mp / (den + dxf));
        tr += W * H * 3; to += b.size();
    }
    if (argc > 2) printf("TOTAL %.0f -> %.0f bytes, %.3f bpp\n", tr, to, 8 * to / (tr / 3));
    if (g_stat) { const char* bn[4] = {"LL", "HL", "LH", "HH"}; double T = to;
        printf("lev band pl  streams  sym/stream   bits/sym  H0/sym  header%%  overhead%%  share%%\n");
        for (int l = 7; l >= 0; l--) for (int b = 0; b < 4; b++) for (int c = 0; c < 2; c++) { St& s = g_st[l][b][c]; if (!s.streams) continue;
            printf("%3d %4s %2s %8.0f %11.0f %10.3f %7.3f %8.2f %10.2f %7.2f\n", l, bn[b], c ? "C" : "Y", s.streams, s.n / s.streams, 8 * s.bytes / s.n, s.ent / s.n,
                100 * s.hdr / s.bytes, 100 * (8 * s.bytes / s.ent - 1), 100 * s.bytes / T); } }
}

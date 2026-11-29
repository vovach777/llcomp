// 8x8 block transforms of vovach777/pct (lifting, integer, reversible) over an int16 plane.
// Input: raw file int32 w, int32 h, then w*h int16. Only full 8x8 blocks (w&~7 x h&~7); the edge is left out.
// Output: for every transform, int16 coefficients in block order, 64 per block (row-major inside the block),
// file <out_prefix>_<name>.bin; every block is inverted and checked bit-exact.
// build: clang++ -O2 -std=c++17 -msse4.1 -I<pct> blk8.cpp -o blk8
#include <cstdint>
#include "base_transforms.hpp"
#include "haar_transform.hpp"
#include "bindct_transform.hpp"
#include "pct_transform.hpp"
#include "ppt_transform.hpp"
#include "dwt53_transform.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
struct T { const char* name; void (*f)(v8hi*); void (*i)(v8hi*); };
int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: blk8 plane.raw out_prefix\n"); return 1; }
    FILE* f = fopen(argv[1], "rb"); int32_t w, h; if (fread(&w, 4, 1, f) != 1 || fread(&h, 4, 1, f) != 1) return 1;
    std::vector<int16_t> p((size_t)w * h); if (fread(p.data(), 2, p.size(), f) != p.size()) return 1; fclose(f);
    T ts[] = {{"haar", haar8x8_forward, haar8x8_inverse}, {"bindct", bindct8x8_forward, bindct8x8_inverse},
              {"pct", pct8x8_forward, pct8x8_inverse}, {"ppt", ppt8x8_forward, ppt8x8_inverse},
              {"ppt2", ppt2_8x8_forward, ppt2_8x8_inverse}, {"dwt53", dwt53_8x8_forward, dwt53_8x8_inverse}};
    const int bw = w / 8, bh = h / 8; int bad = 0;
    for (auto& t : ts) {
        std::vector<int16_t> out; out.reserve((size_t)bw * bh * 64);
        for (int by = 0; by < bh; by++) for (int bx = 0; bx < bw; bx++) {
            v8hi d[8], o[8];
            for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) d[y][x] = p[(size_t)(by * 8 + y) * w + bx * 8 + x];
            memcpy(o, d, sizeof d); t.f(d);
            for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) out.push_back(d[y][x]);
            t.i(d); if (memcmp(o, d, sizeof d)) bad++;
        }
        std::string fn = std::string(argv[2]) + "_" + t.name + ".bin"; FILE* g = fopen(fn.c_str(), "wb");
        int32_t hd[2] = {bw, bh}; fwrite(hd, 4, 2, g); fwrite(out.data(), 2, out.size(), g); fclose(g);
    }
    if (bad) { fprintf(stderr, "%s: %d blocks not invertible\n", argv[1], bad); return 2; }
    return 0;
}

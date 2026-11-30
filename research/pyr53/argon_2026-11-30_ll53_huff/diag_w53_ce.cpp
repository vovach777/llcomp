#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

#define main w53_orig_main
#include "w53_huf_v2.cpp"
#undef main

int main() {
    init_vc();
    auto trn = load_list("train147_ll", "split_train137.txt");
    auto dev = load_list("train147_ll", "split_dev10.txt");
    std::vector<std::string> v41_names;
    { FILE* f = fopen("/working_dir/c_da16cfbddb51a79d/downloads/valid_SHA256SUMS", "r"); char h[128], fn[256]; while (fscanf(f, "%127s %255s", h, fn) == 2) v41_names.push_back(fn); fclose(f); }
    std::vector<LLImg> v41; for (auto& fn : v41_names) v41.push_back(load_ll("valid41_ll/" + fn));

    uint64_t cnt[64][NVC] = {{0}}, cnt_ll[NVC] = {0};
    for (auto& im : trn) {
        PyrDecomp P[3]; for (int pi = 0; pi < 3; ++pi) P[pi] = fwd_53_all(im.p[pi].data(), im.w, im.h, 2);
        for (int pi = 0; pi < 3; ++pi) {
            const auto& ll = P[pi].ll;
            for (int y = 0; y < ll.h; ++y) for (int x = 0; x < ll.w; ++x) {
                int pred = (y == 0 && x == 0) ? 0 : (y == 0 ? ll.d[x - 1] : (x == 0 ? ll.d[(y - 1) * ll.w] : medf(ll.d[y * ll.w + x - 1], ll.d[(y - 1) * ll.w + x], ll.d[(y - 1) * ll.w + x - 1])));
                cnt_ll[get_vc(zz16(int16_t(ll.d[y * ll.w + x] - pred)))]++;
            }
            for (int l = P[pi].L - 1; l >= 0; --l) {
                std::vector<uint16_t> par_sm[3]; bool has_par = (l + 1 < P[pi].L);
                if (has_par) { smooth3x3(P[pi].hl[l+1], par_sm[0]); smooth3x3(P[pi].lh[l+1], par_sm[1]); smooth3x3(P[pi].hh[l+1], par_sm[2]); }
                const PyrBand* bs[3] = {&P[pi].hl[l], &P[pi].lh[l], &P[pi].hh[l]};
                for (int ori = 0; ori < 3; ++ori) {
                    const auto& b = *bs[ori];
                    for (int y = 0; y < b.h; ++y) for (int x = 0; x < b.w; ++x)
                        cnt[rich_ctx(P, par_sm, has_par, pi, l, ori, y, x, b)][get_vc(zz16(b.d[y * b.w + x]))]++;
                }
            }
        }
    }
    double p_ll[NVC], p_c[64][NVC];
    { double t=0; for(int s=0;s<NVC;++s) t+=cnt_ll[s]+0.5; for(int s=0;s<NVC;++s) p_ll[s]=-std::log2((cnt_ll[s]+0.5)/t); }
    for (int c=0;c<64;++c) { double t=0; for(int s=0;s<NVC;++s) t+=cnt[c][s]+0.5; for(int s=0;s<NVC;++s) p_c[c][s]=-std::log2((cnt[c][s]+0.5)/t); }
    auto M = train_v2(trn);

    for (int is_v = 0; is_v < 2; ++is_v) {
        const auto& set = is_v ? v41 : dev;
        double ce_bits = 0.0, huf_bits = 0.0;
        for (auto& im : set) {
            PyrDecomp P[3]; for (int pi = 0; pi < 3; ++pi) P[pi] = fwd_53_all(im.p[pi].data(), im.w, im.h, 2);
            for (int pi = 0; pi < 3; ++pi) {
                const auto& ll = P[pi].ll;
                for (int y = 0; y < ll.h; ++y) for (int x = 0; x < ll.w; ++x) {
                    int pred = (y == 0 && x == 0) ? 0 : (y == 0 ? ll.d[x - 1] : (x == 0 ? ll.d[(y - 1) * ll.w] : medf(ll.d[y * ll.w + x - 1], ll.d[(y - 1) * ll.w + x], ll.d[(y - 1) * ll.w + x - 1])));
                    int vc = get_vc(zz16(int16_t(ll.d[y * ll.w + x] - pred)));
                    ce_bits += p_ll[vc] + vc_bits[vc];
                    huf_bits += M.Hll.lens[vc] + vc_bits[vc];
                }
                for (int l = P[pi].L - 1; l >= 0; --l) {
                    std::vector<uint16_t> par_sm[3]; bool has_par = (l + 1 < P[pi].L);
                    if (has_par) { smooth3x3(P[pi].hl[l+1], par_sm[0]); smooth3x3(P[pi].lh[l+1], par_sm[1]); smooth3x3(P[pi].hh[l+1], par_sm[2]); }
                    const PyrBand* bs[3] = {&P[pi].hl[l], &P[pi].lh[l], &P[pi].hh[l]};
                    for (int ori = 0; ori < 3; ++ori) {
                        const auto& b = *bs[ori];
                        for (int y = 0; y < b.h; ++y) for (int x = 0; x < b.w; ++x) {
                            int c = rich_ctx(P, par_sm, has_par, pi, l, ori, y, x, b);
                            int vc = get_vc(zz16(b.d[y * b.w + x]));
                            ce_bits += p_c[c][vc] + vc_bits[vc];
                            huf_bits += M.H[c].lens[vc] + vc_bits[vc];
                        }
                    }
                }
            }
        }
        printf("%s: cross-entropy = %.0f B | Huffman = %.0f B | Huff overhead = +%.0f B (+%.2f%%)\n",
               is_v ? "valid41" : "dev10  ", ce_bits/8.0, huf_bits/8.0, (huf_bits-ce_bits)/8.0, (huf_bits-ce_bits)/ce_bits*100.0);
    }
    return 0;
}

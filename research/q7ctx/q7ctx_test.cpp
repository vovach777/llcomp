// q7ctx_test.cpp - golden sweep: every 1029 cell x 2 planes, mixed 32-lane batches + broadcast
// build: g++ -O2 -std=c++17 -mavx512f -mavx512bw -mavx512vbmi q7ctx_test.cpp -o q7ctx_test
#include "q7ctx_avx512.h"
#include <cstdio>
#include <cstdint>
int main() {
    size_t bad = 0, checked = 0;
    for (int t = 0; t < 2; t++) {
        // mixed batches: 32 different cells per vector (per-lane independence)
        for (int i = 0; i < 1029; i += 32) {
            int16_t sec[32] = {0}, qd[32] = {0}, lv[32] = {0};
            int n = 1029 - i < 32 ? 1029 - i : 32;
            for (int j = 0; j < n; j++) {
                int c = i + j, s = c / 21, dc = (c / 3) % 7, l = c % 3;
                sec[j] = (int16_t)s; qd[j] = (int16_t)(dc - 3); lv[j] = (int16_t)l;
            }
            __m512i g = q7ctx_group_avx512(_mm512_loadu_si512(sec), _mm512_loadu_si512(qd),
                                           _mm512_loadu_si512(lv), t);
            uint16_t out[32]; _mm512_storeu_si512(out, g);
            for (int j = 0; j < n; j++) {
                checked++;
                if (out[j] != GOLDEN_G8[t][i + j]) {
                    if (bad < 8) printf("MIX t=%d c=%d got=%u exp=%u\n", t, i+j, out[j], GOLDEN_G8[t][i+j]);
                    bad++;
                }
            }
        }
        // broadcast: each cell in all 32 lanes
        for (int c = 0; c < 1029; c++) {
            int s = c / 21, dc = (c / 3) % 7, l = c % 3;
            __m512i g = q7ctx_group_avx512(_mm512_set1_epi16((short)s), _mm512_set1_epi16((short)(dc-3)),
                                           _mm512_set1_epi16((short)l), t);
            uint16_t out[32]; _mm512_storeu_si512(out, g);
            for (int j = 0; j < 32; j++) {
                checked++;
                if (out[j] != GOLDEN_G8[t][c]) { if (bad < 8) printf("BC t=%d c=%d\n", t, c); bad++; }
            }
        }
    }
    if (bad) printf("FAILED %zu / %zu\n", bad, checked);
    else printf("GOLDEN SWEEP OK: %zu checks, 0 mismatches\n", checked);
    return bad ? 2 : 0;
}

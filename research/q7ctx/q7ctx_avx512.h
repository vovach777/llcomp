// q7ctx_avx512.h - two-stage q7 context lookup, AVX-512 VBMI (Zen4+/Ice Lake+)
// inputs: 32 x i16 lanes; sec = (3-qa)*7+(qb+3) 0..48, qd = q7(d-b) -3..3, level 0..2
// output: 32 x i16 group 0..7 (low byte of each lane, high byte zero)
#pragma once
#include <immintrin.h>
#include "q7lut_lut.h"

static inline __m512i q7ctx_group_avx512(__m512i sec, __m512i qd, __m512i level, int t) {
    const __m512i L1 = _mm512_load_si512((const void*)LUT1[t]);
    const __m512i T0 = _mm512_load_si512((const void*)&LUT2_G8[t][0]);
    const __m512i T1 = _mm512_load_si512((const void*)&LUT2_G8[t][64]);
    const __m512i T2 = _mm512_load_si512((const void*)&LUT2_G8[t][128]);
    const __m512i T3 = _mm512_load_si512((const void*)&LUT2_G8[t][192]);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ff   = _mm512_set1_epi16(0xFF);

    __m512i v = _mm512_permutexvar_epi8(sec, L1);            // vpermb: odd bytes = L1[0]
    v = _mm512_and_si512(v, ff);                             // keep even byte -> (cls<<1)|flip
    __mmask32 flat  = _mm512_cmpeq_epi16_mask(sec, _mm512_set1_epi16(Q7CTX_FLAT_SECTOR));
    __mmask32 qdneg = _mm512_cmplt_epi16_mask(qd, zero);
    __mmask32 flip  = _mm512_test_epi16_mask(v, _mm512_set1_epi16(1)) | (flat & qdneg);
    __m512i cls = _mm512_srli_epi16(v, 1);
    __m512i qdp = _mm512_mask_sub_epi16(qd, flip, zero, qd); // qd' = qd*f (signed; |qd| only in flat)
    __m512i k = _mm512_add_epi16(_mm512_sub_epi16(_mm512_slli_epi16(cls, 3), cls),
                                 _mm512_add_epi16(qdp, _mm512_set1_epi16(3)));
    k = _mm512_add_epi16(_mm512_add_epi16(k, k), k);         // *3
    k = _mm512_add_epi16(k, level);                          // 0..251
    __m512i g0 = _mm512_permutex2var_epi8(T0, k, T1);
    __m512i g1 = _mm512_permutex2var_epi8(T2, k, T3);
    __mmask32 hi = _mm512_test_epi16_mask(k, _mm512_set1_epi16(128));
    __m512i g = _mm512_mask_blend_epi16(hi, g0, g1);         // epi16, NOT epi8 (mask32!)
    return _mm512_and_si512(g, ff);
}

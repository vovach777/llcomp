alignas(32) static const uint8_t LUT1_FOLD[2][32] = {
  { 18,12,20,20,20,20,22,12,14,16,16,16,16,6,6,8,10,2,10,4,6,7,5,3,0, 0,0,0,0,0,0,0 },  // Y
  { 22, 8, 8, 6, 6,20,22, 8,18,10, 4, 4,18,20,8,10,12,14,16,4,6,7,5,3,0, 0,0,0,0,0,0,0 },  // UV
};

static inline __m256i q7ctx_group_vl(__m256i sec, __m256i qd, __m256i lv, int t) {
    const __m256i zero=_mm256_setzero_si256(), ff=_mm256_set1_epi16(0xFF), one=_mm256_set1_epi16(1);
    __m256i mir = _mm256_min_epi16(sec, _mm256_sub_epi16(_mm256_set1_epi16(48), sec));   // 0..24
    __mmask16 hi = _mm256_cmpgt_epi16_mask(sec, _mm256_set1_epi16(24));
    __m256i v = _mm256_and_si256(
        _mm256_permutexvar_epi8(mir, _mm256_load_si256((const __m256i*)LUT1_FOLD[t])), ff);
    __mmask16 fl = _mm256_test_epi16_mask(v, one) ^ hi;                                  // XOR зеркала
    fl |= _mm256_cmpeq_epi16_mask(sec,_mm256_set1_epi16(Q7CTX_FLAT_SECTOR))
        & _mm256_cmplt_epi16_mask(qd, zero);                                             // flat: из qd
    __m256i cls = _mm256_srli_epi16(v,1);
    __m256i qdp = _mm256_mask_sub_epi16(qd, fl, zero, qd);
    __m256i k = _mm256_add_epi16(_mm256_sub_epi16(_mm256_slli_epi16(cls,3),cls),
                                 _mm256_add_epi16(qdp,_mm256_set1_epi16(3)));
    k = _mm256_add_epi16(_mm256_add_epi16(k,k),k);
    k = _mm256_add_epi16(k,lv);                                                          // 0..251
    const uint8_t* T = LUT2_G8[t];
    #define LD(i) _mm256_load_si256((const __m256i*)(T+32*(i)))
    __m256i p0=_mm256_permutex2var_epi8(LD(0),k,LD(1)), p1=_mm256_permutex2var_epi8(LD(2),k,LD(3));
    __m256i p2=_mm256_permutex2var_epi8(LD(4),k,LD(5)), p3=_mm256_permutex2var_epi8(LD(6),k,LD(7));
    #undef LD
    __mmask16 b6=_mm256_test_epi16_mask(k,_mm256_set1_epi16(64)), b7=_mm256_test_epi16_mask(k,_mm256_set1_epi16(128));
    __m256i g = _mm256_mask_blend_epi16(b7, _mm256_mask_blend_epi16(b6,p0,p1), _mm256_mask_blend_epi16(b6,p2,p3));
    return _mm256_and_si256(g, ff);
}

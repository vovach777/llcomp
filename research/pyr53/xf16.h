// xf16.h - fast integer 5/3 (JPEG 2000 reversible) on int16 planes, AVX2, bit-exact with fwd2/inv2 in pyr53.cpp
// (same order: rows first, then columns; same symmetric extension and rounding).
// Values stay inside int16: 8-bit input, chroma 9 bits, 5/3 growth ~2 bits per level at worst, sums of two
// neighbours < 2^15.
#pragma once
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

namespace xf16 {
static inline __m256i ld(const int16_t* p) { return _mm256_loadu_si256((const __m256i*)p); }
static inline void st(int16_t* p, __m256i v) { _mm256_storeu_si256((__m256i*)p, v); }

// x[0..n) -> E (even samples), O (odd samples)
static inline void split(const int16_t* x, int n, int16_t* E, int16_t* O) {
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i a = ld(x + i), b = ld(x + i + 16);
        __m256i ea = _mm256_srai_epi32(_mm256_slli_epi32(a, 16), 16), eb = _mm256_srai_epi32(_mm256_slli_epi32(b, 16), 16);
        __m256i oa = _mm256_srai_epi32(a, 16), ob = _mm256_srai_epi32(b, 16);
        st(E + i / 2, _mm256_permute4x64_epi64(_mm256_packs_epi32(ea, eb), 0xD8));
        st(O + i / 2, _mm256_permute4x64_epi64(_mm256_packs_epi32(oa, ob), 0xD8));
    }
    for (; i < n; i++) (i & 1 ? O : E)[i >> 1] = x[i];
}
// E, O -> x interleaved
static inline void merge(const int16_t* E, const int16_t* O, int n, int16_t* x) {
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i e = ld(E + i / 2), o = ld(O + i / 2);
        __m256i lo = _mm256_unpacklo_epi16(e, o), hi = _mm256_unpackhi_epi16(e, o);
        st(x + i, _mm256_permute2x128_si256(lo, hi, 0x20)); st(x + i + 16, _mm256_permute2x128_si256(lo, hi, 0x31));
    }
    for (; i < n; i++) x[i] = (i & 1 ? O : E)[i >> 1];
}
// predict: O[i] -= (E[i] + E[i+1]) >> 1, E[ne] := E[ne-1] style mirror (E[i+1] missing -> E[i])
static inline void predict_to(int16_t* out, const int16_t* O, const int16_t* E, int ne, int no, int sign);
static inline void predict(int16_t* O, const int16_t* E, int ne, int no, int sign) { predict_to(O, O, E, ne, no, sign); }
static inline void predict_to(int16_t* out, const int16_t* O, const int16_t* E, int ne, int no, int sign) {
    int last = (no < ne) ? no : no - 1;          // indices with a real E[i+1]
    int i = 0;
    for (; i + 16 <= last; i += 16) {
        __m256i p = _mm256_srai_epi16(_mm256_add_epi16(ld(E + i), ld(E + i + 1)), 1), o = ld(O + i);
        st(out + i, sign > 0 ? _mm256_sub_epi16(o, p) : _mm256_add_epi16(o, p));
    }
    for (; i < no; i++) { int b = (i + 1 < ne) ? E[i + 1] : E[i]; int p = (E[i] + b) >> 1; out[i] = int16_t(sign > 0 ? O[i] - p : O[i] + p); }
}
// update: E[i] += (O[i-1] + O[i] + 2) >> 2, O[-1] := O[0], O[no] := O[no-1]
static inline void update_to(int16_t* out, const int16_t* E, const int16_t* O, int ne, int no, int sign);
static inline void update(int16_t* E, const int16_t* O, int ne, int no, int sign) { update_to(E, E, O, ne, no, sign); }
static inline void update_to(int16_t* out, const int16_t* E, const int16_t* O, int ne, int no, int sign) {
    const __m256i two = _mm256_set1_epi16(2);
    auto one = [&](int i) { int dl = O[i > 0 ? i - 1 : 0], dc = O[i < no ? i : no - 1]; int u = (dl + dc + 2) >> 2; out[i] = int16_t(sign > 0 ? E[i] + u : E[i] - u); };
    one(0);
    int i = 1, end = std::min(ne, no);           // indices with both O[i-1] and O[i]
    for (; i + 16 <= end; i += 16) {
        __m256i u = _mm256_srai_epi16(_mm256_add_epi16(_mm256_add_epi16(ld(O + i - 1), ld(O + i)), two), 2), e = ld(E + i);
        st(out + i, sign > 0 ? _mm256_add_epi16(e, u) : _mm256_sub_epi16(e, u));
    }
    for (; i < ne; i++) one(i);
}
// one row: x[0..n) -> [s (ne) | d (no)] in place, tE/tO scratch
static inline void fwd_row(int16_t* x, int n, int16_t* tE, int16_t* tO) {
    if (n < 2) return;
    int ne = (n + 1) / 2, no = n / 2;
    split(x, n, tE, tO); predict_to(x + ne, tO, tE, ne, no, +1); update_to(x, tE, x + ne, ne, no, +1);
}
static inline void inv_row(int16_t* x, int n, int16_t* tE, int16_t* tO) {
    if (n < 2) return;
    int ne = (n + 1) / 2, no = n / 2;
    update_to(tE, x, x + ne, ne, no, -1); predict_to(tO, x + ne, tE, ne, no, -1); merge(tE, tO, n, x);
}
// rows as vectors: r = r op ((a + b) >> 1) / ((a + b + 2) >> 2)
static inline void vrow_pred(int16_t* o, const int16_t* a, const int16_t* b, int w, int sign) {
    int x = 0;
    for (; x + 16 <= w; x += 16) { __m256i p = _mm256_srai_epi16(_mm256_add_epi16(ld(a + x), ld(b + x)), 1), v = ld(o + x); st(o + x, sign > 0 ? _mm256_sub_epi16(v, p) : _mm256_add_epi16(v, p)); }
    for (; x < w; x++) { int p = (a[x] + b[x]) >> 1; o[x] = int16_t(sign > 0 ? o[x] - p : o[x] + p); }
}
static inline void vrow_upd(int16_t* e, const int16_t* a, const int16_t* b, int w, int sign) {
    const __m256i two = _mm256_set1_epi16(2); int x = 0;
    for (; x + 16 <= w; x += 16) { __m256i u = _mm256_srai_epi16(_mm256_add_epi16(_mm256_add_epi16(ld(a + x), ld(b + x)), two), 2), v = ld(e + x); st(e + x, sign > 0 ? _mm256_add_epi16(v, u) : _mm256_sub_epi16(v, u)); }
    for (; x < w; x++) { int u = (a[x] + b[x] + 2) >> 2; e[x] = int16_t(sign > 0 ? e[x] + u : e[x] - u); }
}

struct Work { std::vector<int16_t> E, O, D; };

// one level on the top-left w x h region (row stride W)
static void fwd2(int16_t* P, int W, int w, int h, Work& k) {
    k.E.resize(w + 32); k.O.resize(w + 32);
    for (int y = 0; y < h; y++) fwd_row(P + (size_t)y * W, w, k.E.data(), k.O.data());
    if (h < 2) return;
    int ne = (h + 1) / 2, no = h / 2; auto R = [&](int y) { return P + (size_t)y * W; };
    k.D.resize((size_t)no * w);
    for (int i = 0; i < no; i++) {               // d rows into D (odd rows untouched in P until the end)
        int16_t* d = k.D.data() + (size_t)i * w; memcpy(d, R(2 * i + 1), w * 2);
        vrow_pred(d, R(2 * i), R(2 * i + 2 < h ? 2 * i + 2 : 2 * i), w, +1);
    }
    for (int i = 0; i < ne; i++) {               // s rows in place in the even rows, then moved up to row i
        const int16_t* dl = k.D.data() + (size_t)(i > 0 ? i - 1 : 0) * w; const int16_t* dc = k.D.data() + (size_t)(i < no ? i : no - 1) * w;
        vrow_upd(R(2 * i), dl, dc, w, +1);
        if (i) memcpy(R(i), R(2 * i), w * 2);     // row i is either an odd row (already in D) or an even row already moved
    }
    for (int i = 0; i < no; i++) memcpy(R(ne + i), k.D.data() + (size_t)i * w, w * 2);
}
static void inv2(int16_t* P, int W, int w, int h, Work& k) {
    if (h >= 2) {
        int ne = (h + 1) / 2, no = h / 2; auto R = [&](int y) { return P + (size_t)y * W; };
        k.D.resize((size_t)no * w);
        for (int i = 0; i < no; i++) memcpy(k.D.data() + (size_t)i * w, R(ne + i), w * 2);
        for (int i = ne - 1; i >= 0; i--) {       // s rows back down to the even rows (backwards: no overlap), undo update
            if (i) memcpy(R(2 * i), R(i), w * 2);
            const int16_t* dl = k.D.data() + (size_t)(i > 0 ? i - 1 : 0) * w; const int16_t* dc = k.D.data() + (size_t)(i < no ? i : no - 1) * w;
            vrow_upd(R(2 * i), dl, dc, w, -1);
        }
        for (int i = 0; i < no; i++) {
            int16_t* o = R(2 * i + 1); memcpy(o, k.D.data() + (size_t)i * w, w * 2);
            vrow_pred(o, R(2 * i), R(2 * i + 2 < h ? 2 * i + 2 : 2 * i), w, -1);
        }
    }
    k.E.resize(w + 32); k.O.resize(w + 32);
    for (int y = 0; y < h; y++) inv_row(P + (size_t)y * W, w, k.E.data(), k.O.data());
}


// ---- in-place layout (no row moves): the vertical step lifts even/odd rows where they are, so level l works on
// rows y * 2^l (row stride W << l); the horizontal step leaves every row as [L | H]. Mallat position (y, x) of a
// coefficient is mapped by mallat_row(); values are bit-exact with fwd2 above.
static inline void fwd_row_ip(int16_t* x, int n, int16_t* tE, int16_t* tO) {
    if (n < 2) return;
    int ne = (n + 1) / 2, no = n / 2;
    split(x, n, tE, tO); predict(tO, tE, ne, no, +1); update(tE, tO, ne, no, +1);
    memcpy(x, tE, ne * 2); memcpy(x + ne, tO, no * 2);
}
// region w x h, rows at P + r * S
static void fwd2_ip(int16_t* P, size_t S, int w, int h, Work& k) {
    k.E.resize(w + 32); k.O.resize(w + 32);
    for (int y = 0; y < h; y++) fwd_row(P + (size_t)y * S, w, k.E.data(), k.O.data());
    if (h < 2) return;
    int ne = (h + 1) / 2, no = h / 2; auto R = [&](int r) { return P + (size_t)r * S; };
    for (int i = 0; i < no; i++) vrow_pred(R(2 * i + 1), R(2 * i), R(2 * i + 2 < h ? 2 * i + 2 : 2 * i), w, +1);
    for (int i = 0; i < ne; i++) vrow_upd(R(2 * i), R(2 * (i > 0 ? i - 1 : 0) + 1), R(2 * (i < no ? i : no - 1) + 1), w, +1);
}
static void inv2_ip(int16_t* P, size_t S, int w, int h, Work& k) {
    if (h >= 2) {
        int ne = (h + 1) / 2, no = h / 2; auto R = [&](int r) { return P + (size_t)r * S; };
        for (int i = 0; i < ne; i++) vrow_upd(R(2 * i), R(2 * (i > 0 ? i - 1 : 0) + 1), R(2 * (i < no ? i : no - 1) + 1), w, -1);
        for (int i = 0; i < no; i++) vrow_pred(R(2 * i + 1), R(2 * i), R(2 * i + 2 < h ? 2 * i + 2 : 2 * i), w, -1);
    }
    k.E.resize(w + 32); k.O.resize(w + 32);
    for (int y = 0; y < h; y++) inv_row(P + (size_t)y * S, w, k.E.data(), k.O.data());
}
// physical row of Mallat coefficient (y, x) for level sizes lw/lh (lw[0] = W ... lw[L] = LL)
static inline size_t mallat_row(int y, int x, const std::vector<int>& lw, const std::vector<int>& lh, int L) {
    for (int l = 0; l < L; l++) {
        int cw = (lw[l] + 1) / 2, ch = (lh[l] + 1) / 2;
        if (x >= cw || y >= ch) { int r = y < ch ? 2 * y : 2 * (y - ch) + 1; return (size_t)r << l; }
    }
    return (size_t)y << L;
}

// RCT (JPEG 2000): Y = (R+2G+B)>>2, U = B-G, V = R-G and back. Vector path = plt2/hlc rct_row / irct_row
// (forward: plt2/palic-1/rgb.hpp convert_to_plannar_line_8to16_48, 16 px; tail block overlapped), included by the
// caller when XF16_HLC_RCT is defined; scalar fallback otherwise.
#ifdef XF16_HLC_RCT
static inline void rct(const uint8_t* rgb, size_t n, int16_t* Y, int16_t* U, int16_t* V) { rct_row(rgb, int(n), V, U, Y); }
static inline void irct(const int16_t* Y, const int16_t* U, const int16_t* V, size_t n, uint8_t* rgb) { irct_row(V, U, Y, int(n), rgb); }
#else
static inline void rct(const uint8_t* rgb, size_t n, int16_t* Y, int16_t* U, int16_t* V) {
    for (size_t i = 0; i < n; i++) { int R = rgb[3 * i], G = rgb[3 * i + 1], B = rgb[3 * i + 2]; Y[i] = int16_t((R + 2 * G + B) >> 2); U[i] = int16_t(B - G); V[i] = int16_t(R - G); }
}
static inline void irct(const int16_t* Y, const int16_t* U, const int16_t* V, size_t n, uint8_t* rgb) {
    for (size_t i = 0; i < n; i++) { int G = Y[i] - ((U[i] + V[i]) >> 2); rgb[3 * i] = uint8_t(V[i] + G); rgb[3 * i + 1] = uint8_t(G); rgb[3 * i + 2] = uint8_t(U[i] + G); }
}
#endif
}  // namespace xf16

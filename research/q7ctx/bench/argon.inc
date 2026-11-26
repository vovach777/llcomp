// ctx4d_avx2.cpp - Ultra-fast AVX2 implementation of HLC5 4-D context + symbol construction
// Build: g++ -O3 -march=native -std=c++17 ctx4d_avx2.cpp -o ctx4d_avx2
#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>

static const int EDGE[2][3] = {{1, 3, 10}, {1, 3, 7}};
static const int VT[2][2]   = {{8, 32}, {3, 8}};
static uint8_t G[2][1029];

// Для быстрого AVX2 gather упакуем G[t] так, чтобы чтение int32 возвращало нужный байт в младшем разряде,
// либо используем прямой uint8_t массив с чтением int32 (запас в 4 байта в конце, чтобы gather не вылез за границу).
alignas(64) static uint8_t G_padded[2][1032];

// --- Скалярный эталон для проверки ---
static int q7_ref(int x, int t) {
    int a = x < 0 ? -x : x, q = (a >= EDGE[t][0]) + (a >= EDGE[t][1]) + (a >= EDGE[t][2]);
    return x < 0 ? -q : q;
}
static int sgn_ref(int x) { return (x > 0) - (x < 0); }
static int wrapv_ref(int e, int nb) { int m = 1 << nb; e &= m - 1; return e >= m / 2 ? e - m : e; }
static int zz_ref(int e) { return e >= 0 ? 2 * e : -2 * e - 1; }

static bool load_groups(const char* path) {
    FILE* fp = fopen(path, "r"); if (!fp) return false;
    char line[512]; int n[2] = {0, 0};
    if (!fgets(line, sizeof line, fp)) { fclose(fp); return false; }
    while (fgets(line, sizeof line, fp)) {
        char plane[8]; int t1, t2, groups, sector, dcell, level, group; long samples;
        if (sscanf(line, "%7[^,],%d,%d,%d,%d,%d,%d,%d,%ld",
                   plane, &t1, &t2, &groups, &sector, &dcell, &level, &group, &samples) != 9) continue;
        if (groups != 8) continue;
        int t = plane[0] == 'Y' ? 0 : 1, cell = ((sector - 1) * 7 + dcell) * 3 + level;
        G[t][cell] = (uint8_t)group;
        G_padded[t][cell] = (uint8_t)group;
        n[t]++;
    }
    fclose(fp);
    return n[0] == 1029 && n[1] == 1029;
}

// ============================================================================
// 1. Векторизованное RCT (RGB24 -> Y, U, V в int16_t)
// ============================================================================
static void rct_rgb_to_yuv_avx2(const uint8_t* __restrict rgb,
                                int16_t* __restrict Y,
                                int16_t* __restrict U,
                                int16_t* __restrict V,
                                size_t N) {
    size_t i = 0;
    // Маски для распаковки 8 пикселей (24 байта) в 16-битные слова R, G, B внутри 128-битных половин
    const __m128i shuf_r = _mm_setr_epi8(0, -1, 3, -1, 6, -1, 9, -1, 12, -1, 15, -1, -1, -1, -1, -1);
    const __m128i shuf_g = _mm_setr_epi8(1, -1, 4, -1, 7, -1, 10, -1, 13, -1, -1, -1, -1, -1, -1, -1);
    const __m128i shuf_b = _mm_setr_epi8(2, -1, 5, -1, 8, -1, 11, -1, 14, -1, -1, -1, -1, -1, -1, -1);

    // Обрабатываем по 16 пикселей (48 байт), безопасный отступ от конца массива
    for (; i + 32 <= N; i += 16) {
        // Загружаем 4 блока по 12 байт (4 пикселя = 12 байт) и расширяем в 256 бит (16 пикселей)
        auto load8px = [&](const uint8_t* p, __m128i& r8, __m128i& g8, __m128i& b8) {
            __m128i raw0 = _mm_loadu_si128((const __m128i*)(p));      // байты 0..15 (пиксели 0..4)
            __m128i raw1 = _mm_loadu_si128((const __m128i*)(p + 12)); // байты 12..27 (пиксели 4..8)
            __m128i r_lo = _mm_shuffle_epi8(raw0, _mm_setr_epi8(0,-1, 3,-1, 6,-1, 9,-1, -1,-1,-1,-1,-1,-1,-1,-1));
            __m128i r_hi = _mm_shuffle_epi8(raw1, _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1, 0,-1, 3,-1, 6,-1, 9,-1));
            r8 = _mm_or_si128(r_lo, r_hi);

            __m128i g_lo = _mm_shuffle_epi8(raw0, _mm_setr_epi8(1,-1, 4,-1, 7,-1, 10,-1, -1,-1,-1,-1,-1,-1,-1,-1));
            __m128i g_hi = _mm_shuffle_epi8(raw1, _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1, 1,-1, 4,-1, 7,-1, 10,-1));
            g8 = _mm_or_si128(g_lo, g_hi);

            __m128i b_lo = _mm_shuffle_epi8(raw0, _mm_setr_epi8(2,-1, 5,-1, 8,-1, 11,-1, -1,-1,-1,-1,-1,-1,-1,-1));
            __m128i b_hi = _mm_shuffle_epi8(raw1, _mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1, 2,-1, 5,-1, 8,-1, 11,-1));
            b8 = _mm_or_si128(b_lo, b_hi);
        };

        __m128i r0, g0, b0, r1, g1, b1;
        load8px(rgb + 3 * i, r0, g0, b0);
        load8px(rgb + 3 * (i + 8), r1, g1, b1);

        __m256i R  = _mm256_set_m128i(r1, r0);
        __m256i Gc = _mm256_set_m128i(g1, g0);
        __m256i B  = _mm256_set_m128i(b1, b0);

        // Y = (R + 2*G + B) >> 2
        __m256i y_val = _mm256_srai_epi16(_mm256_add_epi16(_mm256_add_epi16(R, B), _mm256_slli_epi16(Gc, 1)), 2);
        __m256i u_val = _mm256_sub_epi16(B, Gc);
        __m256i v_val = _mm256_sub_epi16(R, Gc);

        _mm256_storeu_si256((__m256i*)(Y + i), y_val);
        _mm256_storeu_si256((__m256i*)(U + i), u_val);
        _mm256_storeu_si256((__m256i*)(V + i), v_val);
    }
    for (; i < N; i++) {
        int R = rgb[3 * i], Gc = rgb[3 * i + 1], B = rgb[3 * i + 2];
        Y[i] = (int16_t)((R + 2 * Gc + B) >> 2);
        U[i] = (int16_t)(B - Gc);
        V[i] = (int16_t)(R - Gc);
    }
}

// ============================================================================
// 2. Векторизованное ядро AVX2 (16 пикселей за итерацию)
// ============================================================================
// Вычисляет q7(g) для 16 значений int16_t:
// Возвращает q7(g) в диапазоне [-3 .. +3]
static inline __m256i avx2_q7(__m256i g, __m256i e0_m1, __m256i e1_m1, __m256i e2_m1) {
    __m256i a = _mm256_abs_epi16(g);
    // cmpgt(a, edge - 1) дает -1 (0xFFFF), если a >= edge, иначе 0
    __m256i m0 = _mm256_cmpgt_epi16(a, e0_m1);
    __m256i m1 = _mm256_cmpgt_epi16(a, e1_m1);
    __m256i m2 = _mm256_cmpgt_epi16(a, e2_m1);
    // Сумма трех масок дает -|q| (т.е. 0, -1, -2 или -3)
    __m256i neg_q = _mm256_add_epi16(_mm256_add_epi16(m0, m1), m2);
    // Чтобы получить +|q| при g > 0 и -|q| при g < 0, инвертируем знак g:
    __m256i neg_g = _mm256_sub_epi16(_mm256_setzero_si256(), g);
    return _mm256_sign_epi16(neg_q, neg_g);
}

static void encode_plane_avx2(const int16_t* __restrict P,
                              uint16_t* __restrict packed_out,
                              int W, int H, int k) {
    const int t  = k ? 1 : 0;
    const int nb = k ? 9 : 8;
    const int shift_wrap = 16 - nb; // 8 для Y, 7 для U/V

    // Константы AVX2
    const __m256i v_e0_m1  = _mm256_set1_epi16(EDGE[t][0] - 1);
    const __m256i v_e1_m1  = _mm256_set1_epi16(EDGE[t][1] - 1);
    const __m256i v_e2_m1  = _mm256_set1_epi16(EDGE[t][2] - 1);
    const __m256i v_vt0_m1 = _mm256_set1_epi16(VT[t][0] - 1);
    const __m256i v_vt1_m1 = _mm256_set1_epi16(VT[t][1] - 1);

    const __m256i v_3      = _mm256_set1_epi16(3);
    const __m256i v_7      = _mm256_set1_epi16(7);
    const __m256i v_1      = _mm256_set1_epi16(1);
    const __m256i v_stream_base = _mm256_set1_epi16(t * 8);
    const __m256i v_mask_u8 = _mm256_set1_epi32(0xFF);

    const uint8_t* G_ptr = G_padded[t];

    // Halo-буферы со сдвигом +16 (чтобы индекс -1 был валидным и выровненным)
    const int stride = ((W + 64) + 15) & ~15;
    std::vector<int16_t> buf_P_up(stride, 0), buf_P_cur(stride, 0);
    std::vector<int16_t> buf_Z_up(stride, 0), buf_Z_cur(stride, 0);

    int16_t* P_up  = buf_P_up.data()  + 16;
    int16_t* P_cur = buf_P_cur.data() + 16;
    int16_t* Z_up  = buf_Z_up.data()  + 16;
    int16_t* Z_cur = buf_Z_cur.data() + 16;

    for (int y = 0; y < H; y++) {
        // Копируем текущую строку P и выставляем граничные условия (halo)
        std::memcpy(P_cur, P + (size_t)y * W, W * sizeof(int16_t));

        if (y == 0) {
            // При y == 0: b = c = d = 0, и при x = 0: a = b = 0
            std::memset(P_up - 1, 0, (W + 2) * sizeof(int16_t));
            P_cur[-1] = 0;
            std::memset(Z_up - 1, 0, (W + 2) * sizeof(int16_t));
        } else {
            // При y > 0:
            // x = 0 -> a = c = b (значит P_cur[-1] = b[0] = P_up[0], P_up[-1] = b[0] = P_up[0])
            P_cur[-1] = P_up[0];
            P_up[-1]  = P_up[0];
            // x = W-1 -> d = b (значит P_up[W] = P_up[W-1])
            P_up[W]   = P_up[W - 1];
            // Для Z_up: zl = 0 при x=0, zr = 0 при x=W-1
            Z_up[-1]  = 0;
            Z_up[W]   = 0;
        }

        uint16_t* out_row = packed_out + (size_t)y * W;

        for (int x = 0; x < W; x += 16) {
            // 1. Загрузка соседей (все невыровненные чтения идут из горячего L1-кэша без проверок границ!)
            __m256i vx = _mm256_loadu_si256((const __m256i*)(P_cur + x));
            __m256i va = _mm256_loadu_si256((const __m256i*)(P_cur + x - 1));
            __m256i vb = _mm256_loadu_si256((const __m256i*)(P_up  + x));
            __m256i vc = _mm256_loadu_si256((const __m256i*)(P_up  + x - 1));
            __m256i vd = _mm256_loadu_si256((const __m256i*)(P_up  + x + 1));

            // 2. Градиенты: ga = c - a, gb = c - b, gd = d - b
            __m256i vga = _mm256_sub_epi16(vc, va);
            __m256i vgb = _mm256_sub_epi16(vc, vb);
            __m256i vgd = _mm256_sub_epi16(vd, vb);

            // 3. Квантование q7
            __m256i q_ga = avx2_q7(vga, v_e0_m1, v_e1_m1, v_e2_m1);
            __m256i q_gb = avx2_q7(vgb, v_e0_m1, v_e1_m1, v_e2_m1);
            __m256i q_gd = avx2_q7(vgd, v_e0_m1, v_e1_m1, v_e2_m1);

            // sector = (3 - q(ga)) * 7 + (q(gb) + 3)
            __m256i sec = _mm256_add_epi16(
                _mm256_mullo_epi16(_mm256_sub_epi16(v_3, q_ga), v_7),
                _mm256_add_epi16(q_gb, v_3)
            );
            // dcell = q(gd) + 3
            __m256i dcell = _mm256_add_epi16(q_gd, v_3);

            // 4. Вычисление v = max(zl, zc, zr) и level = (v >= t1) + (v >= t2)
            __m256i zl = _mm256_loadu_si256((const __m256i*)(Z_up + x - 1));
            __m256i zc = _mm256_loadu_si256((const __m256i*)(Z_up + x));
            __m256i zr = _mm256_loadu_si256((const __m256i*)(Z_up + x + 1));
            __m256i vv = _mm256_max_epi16(_mm256_max_epi16(zl, zc), zr);

            // cmpgt возвращает -1, поэтому вычитаем маски: level = 0 - m_t0 - m_t1
            __m256i m_t0  = _mm256_cmpgt_epi16(vv, v_vt0_m1);
            __m256i m_t1  = _mm256_cmpgt_epi16(vv, v_vt1_m1);
            __m256i level = _mm256_sub_epi16(_mm256_setzero_si256(), _mm256_add_epi16(m_t0, m_t1));

            // 5. cell = (sector * 7 + dcell) * 3 + level  (0..1028)
            __m256i cell = _mm256_add_epi16(
                _mm256_mullo_epi16(_mm256_add_epi16(_mm256_mullo_epi16(sec, v_7), dcell), v_3),
                level
            );

            // 6. Чтение G[t][cell] через 2x AVX2 Gather (распаковка 16x int16 -> 2x 8x int32)
            __m256i cell_lo32 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(cell));
            __m256i cell_hi32 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(cell, 1));

            __m256i g_lo32 = _mm256_and_si256(_mm256_i32gather_epi32((const int*)G_ptr, cell_lo32, 1), v_mask_u8);
            __m256i g_hi32 = _mm256_and_si256(_mm256_i32gather_epi32((const int*)G_ptr, cell_hi32, 1), v_mask_u8);

            // Собираем обратно в 16-битный вектор в правильном порядке половин
            __m256i group = _mm256_permute4x64_epi64(_mm256_packs_epi32(g_lo32, g_hi32), _MM_SHUFFLE(3, 1, 2, 0));
            __m256i vstream = _mm256_add_epi16(v_stream_base, group);

            // 7. MED предиктор: f = clamp(ga + gb, min(ga, gb), max(ga, gb))
            __m256i lo = _mm256_min_epi16(vga, vgb);
            __m256i hi = _mm256_max_epi16(vga, vgb);
            __m256i vf = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(vga, vgb), lo), hi);

            // 8. Вычисление знака s = ga ? sgn(ga) : (gb ? sgn(gb) : +1)
            // s_ga и s_gb принимают значения {-1, 0, +1}
            __m256i s_ga = _mm256_sign_epi16(v_1, vga);
            __m256i s_gb = _mm256_sign_epi16(v_1, vgb);
            // comb = 4*s_ga + 2*s_gb + 1 (всегда != 0, знак совпадает с приоритетом ga -> gb -> +1)
            __m256i comb = _mm256_add_epi16(_mm256_add_epi16(_mm256_slli_epi16(s_ga, 2), _mm256_slli_epi16(s_gb, 1)), v_1);

            // diff = x - c + f, затем умножаем на s через vpsignw!
            __m256i diff = _mm256_add_epi16(_mm256_sub_epi16(vx, vc), vf);
            __m256i s_diff = _mm256_sign_epi16(diff, comb);

            // 9. wrapv(s_diff, nb) через сдвиг влево-вправо (знаковое расширение с бита nb-1)
            __m256i ve = _mm256_srai_epi16(_mm256_slli_epi16(s_diff, shift_wrap), shift_wrap);

            // 10. ZigZag: z = (e >= 0) ? 2*e : -2*e - 1  ===  (e << 1) ^ (e >> 15)
            __m256i vz = _mm256_xor_si256(_mm256_slli_epi16(ve, 1), _mm256_srai_epi16(ve, 15));

            // Сохраняем Z_cur для следующей строки
            _mm256_storeu_si256((__m256i*)(Z_cur + x), vz);

            // 11. Упаковка: packed = (z << 4) | stream
            __m256i vpacked = _mm256_or_si256(_mm256_slli_epi16(vz, 4), vstream);
            _mm256_storeu_si256((__m256i*)(out_row + x), vpacked);
        }

        // Обмен указателей строк (O(1) вместо копирования)
        std::swap(P_up, P_cur);
        std::swap(Z_up, Z_cur);
    }
}

int argon_main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s image.ppm groups.csv\n", argv[0]); return 1; }
    if (!load_groups(argv[2])) { fprintf(stderr, "bad groups CSV\n"); return 1; }

    FILE* fp = fopen(argv[1], "rb"); int W, H, mx;
    if (!fp || fscanf(fp, "P6 %d %d %d", &W, &H, &mx) != 3) { fprintf(stderr, "need a binary P6 PPM\n"); return 1; }
    fgetc(fp);
    std::vector<uint8_t> rgb((size_t)W * H * 3);
    if (fread(rgb.data(), 1, rgb.size(), fp) != rgb.size()) return 1;
    fclose(fp);

    size_t N = (size_t)W * H;
    // Выделяем с запасом +32 элемента, чтобы последний векторный шаг не вылез за массив
    std::vector<int16_t> P16[3];
    for (int k = 0; k < 3; k++) P16[k].resize(N + 32, 0);
    std::vector<uint16_t> packed_avx((N + 32) * 3, 0);

    auto t0 = std::chrono::high_resolution_clock::now();

    // 1. Векторизованное RCT
    rct_rgb_to_yuv_avx2(rgb.data(), P16[0].data(), P16[1].data(), P16[2].data(), N);

    // 2. Векторизованное кодирование всех 3 плоскостей
    for (int k = 0; k < 3; k++) {
        encode_plane_avx2(P16[k].data(), packed_avx.data() + k * (N + 16), W, H, k);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("AVX2 RCT + 4D Context Encoding: %.3f ms (%.1f MPix/s, %.1f MSym/s)\n",
           ms, (N / 1e6) / (ms / 1e3), (3.0 * N / 1e6) / (ms / 1e3));

    // 3. Проверка побитового совпадения со скалярным эталоном
    size_t mismatches = 0;
    for (int k = 0; k < 3; k++) {
        int t = k ? 1 : 0, nb = k ? 9 : 8;
        std::vector<int> Zup(W, 0), Zcur(W, 0);
        const uint16_t* avx_plane = packed_avx.data() + k * (N + 16);
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                auto at = [&](int xx, int yy) -> int { return P16[k][(size_t)yy * W + xx]; };
                int b = y ? at(x, y - 1) : 0;
                int a = x ? at(x - 1, y) : b;
                int c = (x && y) ? at(x - 1, y - 1) : b;
                int d = y ? (x + 1 < W ? at(x + 1, y - 1) : b) : 0;
                int ga = c - a, gb = c - b, gd = d - b;
                int sector = (3 - q7_ref(ga, t)) * 7 + (q7_ref(gb, t) + 3), dcell = q7_ref(gd, t) + 3;
                int v = 0;
                if (y) {
                    int zl = x ? Zup[x - 1] : 0, zc = Zup[x], zr = x + 1 < W ? Zup[x + 1] : 0;
                    v = std::max({zl, zc, zr});
                }
                int level = (v >= VT[t][0]) + (v >= VT[t][1]);
                int cell = (sector * 7 + dcell) * 3 + level;
                int s = ga ? sgn_ref(ga) : (gb ? sgn_ref(gb) : 1);
                int lo = std::min(ga, gb), hi = std::max(ga, gb), f = std::clamp(ga + gb, lo, hi);
                int stream_id = t * 8 + G[t][cell];
                int e = wrapv_ref(s * (at(x, y) - c + f), nb), z = zz_ref(e);
                Zcur[x] = z;
                uint16_t ref_p = (uint16_t)((z << 4) | stream_id);
                uint16_t avx_p = avx_plane[(size_t)y * W + x];
                if (ref_p != avx_p) {
                    if (mismatches < 5)
                        printf("MISMATCH k=%d y=%d x=%d: ref=0x%04x avx=0x%04x\n", k, y, x, ref_p, avx_p);
                    mismatches++;
                }
            }
            std::swap(Zup, Zcur);
        }
    }
    printf(mismatches == 0 ? "Verification vs Scalar Reference: 100%% BIT-EXACT OK!\n"
                           : "Verification FAILED (%zu mismatches)\n", mismatches);
    return mismatches == 0 ? 0 : 2;
}


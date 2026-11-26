# Encoder speed: context lookup x vector width

Intel Xeon @ 2.30 GHz (AVX-512 VBMI), g++ -O3 -march=native, taskset 1 core, Kodak 24 (6.0 Mpx x 3 planes),
best of 15 per image, 3 runs. Same machine, same run: compare ratios only, not absolute ns/px across machines.

    g++ -O3 -std=c++17 -march=native bench3.cpp -o bench3 && ./bench3 q7d_max3_groups.csv 15 kodim*.ppm

| encoder | ns/px | vs Argon |
|---|---|---|
| Argon AVX2, 16 lanes, gather 1029 (aligned loads fixed to loadu) | 2.07 | 1.00 |
| 16 lanes, two-stage map (VL+VBMI: vpermb + 4 vpermi2b + 3 blends) | 2.31 | 0.90 (slower) |
| 32 lanes, gather 1029 (zmm vpgatherdd x2) | 1.74 | 1.19 |
| 32 lanes, two-stage map (Qwen, ctx4d_q7ctx_avx512.cpp) | 1.61 | 1.28 |

(an earlier quieter run: Argon 1.87, two-stage 32 1.46, x1.28)

- Most of the gain is the 32-lane width (x1.19 with the same gather); the two-stage map adds ~7% on top at 32 lanes.
- At 16 lanes the two-stage map is SLOWER than gather on this Intel core (gather is cheap here, the 64-byte ymm
  vpermi2b needs 4 permutes + 3 blends). On AMD gather is slower; check on the 9900X before deciding 16 vs 32.
- 32-lane gather output == Argon output symbol for symbol (chk_g512.cpp: Kodak 01, 05, 701x333 crop).

Checks: vltest.cpp, the 16-lane kernel and LUT1_FOLD against GOLDEN_G8: 0 / 2058, LUT1_FOLD 0 bad.
Fixed in Qwen's 16-lane kernel (vl.inc): the third blend tested k & 192 (true for every k >= 64) -> 924 / 2058 wrong;
now blend by bit 6 inside each 128-byte half, then by bit 7. Also a const void* -> const __m256i* cast (did not compile).

## Second machine (Qwen agent, 2026-11-26)

Intel Xeon family 6 model 173 (Granite Rapids class), KVM, g++ 12.2, cff69ca, 1 core. All three checks passed
(golden 67914/0, VL 0/2058 + LUT1_FOLD 0, 32-lane gather == Argon). Median of 3 runs, ns/px (ratio to Argon):

| encoder | Kodak 24 (9.4 Mpx) | screens full12 (75 Mpx, runs 4-6) |
|---|---|---|
| Argon AVX2 16, gather | 2.095 (1.00) | 2.367 (1.00) |
| 16 lanes, two-stage (VL) | 2.364 (0.89) | 2.617 (0.90) |
| 32 lanes, gather | 1.851 (1.13) | 2.191 (1.08) |
| 32 lanes, two-stage | 1.711 (1.22) | 2.003 (1.18) |

Same picture as the first Xeon: two-stage loses at 16 lanes, wins x1.18-1.22 at 32. AMD (Zen 4/5) still unmeasured.

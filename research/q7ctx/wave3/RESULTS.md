# Wavefront decoder, round 3 (D3): real rANS per lane in layout D2 (Qwen agent, 2026-11-27)

32 rANS states = 32 wave lanes, 8 static models per plane (one per group), SCALE = 12, alphabet 0..E-1 + escape
(E = 63), escape tail as raw bits through a second rANS step, a branch skips the escape step when no lane
escaped. Header 1160 B per plane (frequencies 8 x 64 x u16, 32 final states). One word block per plane.
Byte-exact (agent: 366 M comparisons over 6 SCALE x E combos; Claude re-ran Kodak, crops, flat / sparse /
checker synthetic images: 11.9 M, 0 mismatches).

Agent, Kodak 24 (Xeon model 173), ns/px for 3 planes:

| | Kodak | screens 12 |
|---|---|---|
| full decode (context + rANS) | 5.94 (2.11 x honest C) | 5.83 (1.89 x C) |
| full encoder | 27.5 | 29.8 |
| size vs H0 by group | 9.569 vs 9.439 (+1.4%) | 1.267 vs 1.182 (+7.1%) |

Claude, Kodak 500x500, same code: decode 5.02 (C 2.24), encoder 14.3, 9.80 vs 9.63 bpp.

Bugs found by the agent:
- `sgnv` in wave_dec.h since round 1 returned 0 for g < 0 (MED sign): encoder and decoder agreed, so the
  roundtrips of rounds 1-2 passed, but groups/symbols differed from ctx4d_q7ctx_avx512.cpp. Speeds of
  rounds 1-2 are unaffected; fixed here (wave/ and wave2/ keep the bug).
- rc64 rans16x16: reciprocal inexact for x >= 2^31 (fixed in rc64 1efd3a5, plus the signed renorm compare
  in the AVX2 decoder). The agent used his own correction `q -= q*freq > x`.

Open: the encoder is now the bottleneck (histogram 2.8 and scalar rANS 4.9 ns/px per plane on the agent's
run, vs 3 t/sym in rc64); screens lose 7% to escape + 12-bit precision.

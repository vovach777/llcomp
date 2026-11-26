# Wavefront decoder prototype (Qwen agent, 2026-11-27) + dead-code fix (Claude)

Skew t = x + 2i, lane i = row of a 16/32-row band, a/b/c/d and the three z of the row above come from the
last three steps (lane shift with one vpermi2w that also injects the previous band's last row).
Entropy stage is a stub: z are given; layouts C (z in decode order), A (16 queues per row, gather/scatter
cursors), B (shared queues in wave order per half-wave, vpconflictd rank). Write-back: skew buffer + 32x32
transpose. wave_test: byte-exact Y/U/V on Kodak, screens and odd crops (both machines).

## Fix: in layout C the context map was dead code

Layout C loads z directly and never uses `stream`, so the compiler removed the whole q7 / map / gather
computation. Qwen's C numbers (decoder 0.93x encoder; gather == two-stage) measured a decoder without context.
`wave_dec.h` now pins `stream` with an empty asm (define WAVE_NO_SINK for the old behaviour).

Intel Xeon @ 2.3 GHz (AVX-512 VBMI), 1 core, Kodak 24 resized to 500x500 (6 Mpx), 2 runs, ns/px:

| variant | no sink (Qwen) | with sink (honest) |
|---|---|---|
| encoder 32, two-stage, raster | 1.40 | 1.40 |
| dec 32, two-stage, C | 1.27 | **2.31-2.43** (1.7x encoder) |
| dec 32, gather 1029, C | 1.28 | 2.58-2.66 |
| dec 16, two-stage, C | 1.79 | 3.57-3.64 |
| dec 16, gather, C | 1.79 | 3.24-3.26 |
| dec 32, two-stage, C, 2 waves | 1.32 | 2.54-2.58 |
| dec 32, two-stage, A | 5.49-5.58 | 5.43-5.54 |
| dec 32, two-stage, B/2 | 6.48-6.62 | 6.54-6.76 |
| dec 32, C, no write-back (diagnostic) | 0.95 | 1.98-2.02 |

- The context is on the decoder's critical path: at 32 lanes the two-stage map is ~10% faster than gather
  (at 16 lanes gather wins, as in the encoder).
- 32 lanes vs 16: x1.5.
- Two interleaved waves (planes) do not help.
- Stream reading A costs x2.3 over C, B/2 x2.8 (not x4-5): still the main open format question.

Note (2026-11-27): `sgnv` here returns 0 for g < 0 (MED sign bug, found in round 3); timings are unaffected, symbol statistics differ. Fixed in wave3/.

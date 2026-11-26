# q7ctx: context maps for the 4-D q7 context without the 1029-cell table

Question: can the 1029-cell context (49 sectors q7(c-a) × q7(c-b), 7 cells q7(d-b), 3 error levels of
v = max(E3, E2, E4) in zigzag) be computed without a gather into a 1029-byte table, for a wavefront decoder?

`llcomp_q7d_ctx.py` = `llcomp_q7d.py` (rc, d34592e) + two flags:
- `--fix`: skip the t1/t2 sweep, use the best thresholds (Y 8/32, U/V 3/8 in zigzag);
- `--ctx`: compare context maps with the learned 1029-map at the same thresholds. Groups are learned on the
  even files (train), bits measured on the odd files (test); two-stage classes are also clustered on train only.

Run (CLIC 2020 professional train, 585 png, Google Drive: datasets/clic2020_professional_train; Grok bot, 72 s with cache):

    python3 research/q7ctx/llcomp_q7d_ctx.py <585 png> --e3 --zz --v max3 --fix --ctx -o q7ctx

Self-check against the reference q7d_max3 run: 2-D and 4-D lines match within 0.0004.
Result: `q7ctx_zz_clic585.txt`.

## Maps (loss vs the 1029-map, 8 groups)

| map | lookup | Y | U/V |
|---|---|---|---|
| sum \|qa\|+\|qb\|+\|qd\|+lvl (16 keys) | 1 vpshufb | +0.90% | +1.16% |
| B 2·max(\|qa\|,\|qb\|)+\|qd\|+lvl (16) | 1 vpshufb (AVX2) | +0.33% | +0.61% |
| exact magnitudes (192) | table | +0.14% | +0.34% |
| point symmetry q -> -q (516) | table | -0.01% | +0.03% |
| two-stage K=6 (126) | vpermb + vpermi2b | +0.09% | +0.16% |
| two-stage K=8 (168) | vpermb + 2 vpermi2b | +0.04% | +0.06% |
| two-stage K=12 (252) | vpermb + 2 vpermi2b | +0.02% | +0.03% |
| two-stage K=16 (336) | vpermb + 3 vpermi2b | -0.00% | +0.00% |

Two-stage: canonical sector pair under q -> -q (25 pairs) -> K classes (stage 1, with the sign flip f =
sign of the first nonzero of qa, qb, qd; for qa = qb = 0 the flip comes from qd), key = (class, qd·f, level).

- Point symmetry is exact for |e|: the 516-key map loses nothing. The relative signs matter
  (magnitudes only: +0.14% / +0.34%).
- K=12 equals the full table within noise and is the ceiling of the two-permute kernel; K=16 buys nothing.
- B is the AVX2 option at ~0.3% / 0.6%.

`q7ctx_abs_clic585_v1.txt`: the same run without `--zz` (v in |e|); 4-D differs from the reference, the map ranking is the same.

## Runtime tables: `--lut K`

    python3 research/q7ctx/llcomp_q7d_ctx.py <585 png> --e3 --zz --v max3 --fix --lut 12 -o q7ctx

trains the two-stage map on ALL files (the table that goes into the codec) and writes `<o>_lut.h`:
`LUT1[2][64]` (0-based sector s = (3-qa)*7 + (qb+3) -> (cls << 1) | flip; the flat sector qa = qb = 0 is **s = 24**,
flip 0 there, the runtime takes the flip from qd < 0), `LUT2_G<g>[2][256]` (key2 = (cls*7 + qd' + 3)*3 + level ->
group renumbered by mean |e|) and `GOLDEN_G<g>[2][1029]` (group of every cell c = (s*7 + dc)*3 + level through the
runtime path, for kernel unit tests). The script asserts that the runtime path equals the training key on all 1029 cells.

# pyr53: pyramid 5/3 lossless prototype vs JPEG 2000

Question: can a JPEG-2000-style pyramid (whole-image integer 5/3, coarse-to-fine) with our "table by scale" entropy
stage beat JPEG 2000 lossless on size, and how slow is a plain first version?

## Codec (`pyr53.cpp`)

- Colour: RCT as JPEG 2000 (Y = (R+2G+B)>>2, U = B−G, V = R−G).
- Transform: integer 5/3 lifting with update (JPEG 2000 reversible), symmetric extension, levels until the short side
  of LL is ≤ 64 (max 6). Columns are lifted on whole rows (vector-friendly), rows per line. Values leave 0…255
  (LL roughly −84…337, details up to ±400): int32 buffers, no clipping, no mod-256 folding.
- Order: LL of the coarsest level first, then levels coarse → fine, subbands HL, LH, HH, raster.
- LL: MED; context = |e| of left/up/up-right residuals + local gradient.
- Details: no prediction; context activity = (2|left| + 2|up| + |up-left| + |up-right| + |parent| + 3) / 6
  (parent = same subband one level coarser at (x/2, y/2)); 20 classes, 2 per octave.
  Sweeps (5 images): 16 → 20 classes −0.2%, 32 classes −0.27% (small images lose); parent weight 2 → 1 −0.2%,
  other weights ±0.1% (plateau); two axes (neighbours class × parent class, 32 tables) +1.5% worse than the
  single blended scale.
- Tables: Y details 20, chroma details 20, Y LL 1, chroma LL 1 = 42, shared by all levels and orientations.
  Measured: LL needs one table per set (16 → 1 changes nothing but the header, 2 is within 0.04%); details need all 16 (12: +0.1…0.7%,
  8: +1…1.6%, 4: +2.4…4.6%); one detail set shared by Y and chroma costs +0.05…1.0%.
  Symbol = min(zigzag, 15), 15 = escape, tail Rice with k per table (best k from the tail histogram).
- Entropy: static rANS, 12-bit frequencies, byte renormalisation, one stream; tails in a separate bit stream.
- Header: tables packed as in PALIC1 (flag "is zero", value in bit_width(what is left of 4096) bits, last symbol
  takes the remainder), 4-bit Rice k: ~0.5–0.6 KB for 34 tables (64 tables with raw 16-bit frequencies: 1.6–1.9 KB).

Round trip is checked byte-exact for every image (ok=1).

## Results (sandbox Xeon 2.1 GHz, 1 thread; bpp = bits per pixel of the RGB image)

| image | size | pyr53 | J2K (OpenJPEG, RCT, 6 res.) | Δ | pyr53 enc / dec | OpenJPEG dec |
|---|---|---|---|---|---|---|
| alexander-shustov-73 R (boards) | 1024×1361 | 12.530 | 12.821 | −2.3% | ~11 / 10 MP/s | 2.0 MP/s |
| clem-onojeghuo-33741 L (water) | 1024×1365 | 9.884 | 10.100 | −2.1% | ~14 / 14 | 2.5 |
| veeterzy-82537 (strawberry) | 2048×1366 | 10.974 | 11.296 | −2.9% | ~12 / 13 | 2.3 |
| felix-russell-saw-140699 (tattoo man) | 1750×1166 | 9.368 | 9.624 | −2.7% | ~16 / 14 | 2.8 |
| tattoo crop | 193×195 | 13.739 | 13.697 | +0.3% (header 585 B = 0.9%) | | |

Pillow saves JPEG 2000 with `mct=0` by default (no colour transform); without `mct=1` J2K is 9–30% larger, which
would make any comparison look far too good. `j2k_ref.py` sets it.

Time split: context + entropy ≈ 85–90%, transform ≈ 10% (scalar code, nothing vectorised by hand yet).

## Base line on the real FSE (`pyr53_fse4.cpp`, `build_fse4.sh`)

No context: one stream per subband plane (LL residuals after MED, then HL / LH / HH of every level, per colour
plane), each coded by FSE4 from plt2/hlc (FSE from plt2/third_party/fse, 4 interleaved states, adaptive
tableLog ≤ 12, full zigzag alphabet < 1024, no escape). bpp, 1 thread, 2 shared vCPU (timings ±30%):

| image | context + rANS (pyr53) | base, FSE4 | enc / dec base | J2K |
|---|---|---|---|---|
| boards | 12.530 (dec ~9 MP/s) | 13.507 | 37 / 30 MP/s | 12.821 |
| water | 9.884 (~10) | 10.462 | 59 / 52 | 10.100 |
| strawberry | 10.974 (~10) | 11.823 | 62 / 41 | 11.296 |
| tattoo man | 9.368 (~11) | 9.595 | 78 / 50 | 9.624 |
| tattoo crop | 13.739 | 14.079 | | 13.697 |

- The base loses to J2K by 3.5–4.7% on photos: per-subband tables are weaker than EBCOT's neighbour contexts;
  the context version is 5–8% smaller than the base.
- The base decodes at 30–52 MP/s, 3–5× the context version: the context computation and one-state rANS with a
  table switch per symbol are what costs now; the inverse transform is ~30% of the base decode.
- A hand-written tANS that was here first is removed: FSE comes from plt2 (third_party/fse + FSE4).

## Base line, fast (`pyr53_fse4x.cpp`)

Same streams and bytes as `pyr53_fse4.cpp`, but int16 planes in the xf16 in-place layout, xf16 transform, and
tight per-row zigzag / un-zigzag loops (detail bands vectorised, MED only on the tiny LL). Best of 5, 1 thread:

| image | bpp | enc | dec (of it: FSE4 decode / transform) |
|---|---|---|---|
| boards | 13.507 | 118 MP/s | 144 MP/s (5.7 / 2.9 ms of 9.7) |
| water | 10.462 | 119 | 146 (5.8 / 2.7 of 9.6) |
| strawberry | 11.823 | 122 | 148 (11.5 / 5.5 of 18.9) |
| tattoo man | 9.595 | 121 | 153 (8.3 / 3.8 of 13.4) |

FSE4 itself decodes at 1.1–1.4 ns per symbol (three symbols per pixel). The first base line ran at 30–50 MP/s
because of the glue around it (int32 Mallat planes, a scalar un-zigzag loop with the MED branch inside, the old
transform), not because of FSE.

## Cost of the contexts (`ctx_bench.cpp`)

Detail contexts of pyr53 (|left|, |up|, |up-left|, |up-right|, |parent| → 20 classes) on the xf16 planes, no
entropy coding, 1 thread:

| | boards | water | strawberry | tattoo man |
|---|---|---|---|---|
| A encoder: all known, row loops | 1.84 ns/coef | 2.17 | 2.10 | 2.13 |
| B decoder chain: left only after the previous symbol | 6.32 | 7.49 | 7.48 | 7.45 |
| C no left neighbour (rows independent) | 1.79 | 2.07 | 2.08 | 2.03 |

Three coefficients per pixel: B alone limits the decoder to 45–53 MP/s, while FSE4 takes ~1.3 ns per symbol.
A and C are not really vectorised yet (division by 6 and the class table lookup per coefficient); a computed
class (bit length + next bit) should bring them well under 1 ns.

Compression cost of dropping the left neighbour (pyr53, rANS, best weights 0,2,1,1): +1.0% overall
(boards 12.645, water 10.013, strawberry 11.099, tattoo man 9.427, crop 13.847 bpp) — still 0.9–2.0% below J2K.

## Fast transform (`xf16.h`, `xf16_bench.cpp`)

RCT + all 5/3 levels, forward and inverse, 1 thread, best of 9 (sandbox Xeon 2.1 GHz, AVX2):

| | int32 reference (`fwd2`/`inv2`) | int16 AVX2, Mallat layout | **int16 AVX2, in-place layout** |
|---|---|---|---|
| boards 1024×1361 | 140 / 127 MP/s | 372 / 406 | **533 / 555** |
| water 1024×1365 | 147 / 128 | 414 / 426 | **527 / 573** |
| strawberry 2048×1366 | 140 / 141 | 383 / 384 | **526 / 551** |
| tattoo man 1750×1166 | 140 / 134 | 404 / 403 | **573 / 590** |

(forward / inverse; ×3 for MB/s of RGB input: the in-place version runs at ~1.6–1.8 GB/s.)

- int16 planes (values stay within int16), rows split into even/odd with shifts + `packs` + `permute4x64`, merged
  back with `unpack` + `permute2x128`; lifting on the split halves with unaligned loads; edges out of the loops;
  predict / update write straight into the row (no copies).
- Vertical step on whole rows. In-place layout: even/odd rows are lifted where they are, nothing is moved; level l
  works on rows y·2^l (row stride W << l), every row is [L | H]. `mallat_row()` maps a Mallat coefficient to its
  physical row; values are checked bit-exact against the int32 reference, round trip byte-exact.
- RCT: scalar loop is already auto-vectorised (0.6 ms per 1.4 MP); plt2/hlc `rct_row` / `irct_row`
  (`-DXF16_HLC_RCT -I plt2`) is the same forward, slightly faster inverse.
- Not done yet: threads (rows of the horizontal step and column strips of the vertical step are independent),
  plugging xf16 into the coder (the coder still uses int32 Mallat planes).

## CLIC 2020 professional valid, all 41 images (sandbox, byte-exact round trip for all)

| | total bytes | bpp | vs J2K | images better than J2K |
|---|---|---|---|---|
| J2K (OpenJPEG via Pillow, RCT, 6 res.) | 100 540 898 | 8.795 | | |
| base (`pyr53_fse4x`, FSE4 per subband plane) | 107 477 866 | 9.402 | **+6.90%** | 3 / 41 |
| context (`pyr53`, 42 tables, rANS) | 98 596 502 | 8.625 | **−1.93%** | 40 / 41 |

- Base: from −0.8% (kazuend) to +20.6% (vita-vilcina); worst are images with large smooth / bokeh areas next to
  texture (vita-vilcina +20.6%, wojciech-szaturski +20.2%, michael-durana +17.9%, stefan-kunze +17.4%): one table
  per plane mixes flat and busy regions, which is exactly what the contexts separate.
- Context: from −3.8% (schicka) to +0.6% (alejandro-escamilla, the only loss); per-image mean −1.97%.

## Base on 288×288 tiles (`pyr53_tiles.cpp`), CLIC valid 41 images

| | total bytes | vs J2K | better than J2K | vita-vilcina |
|---|---|---|---|---|
| base, whole image | 107 477 866 | +6.90% | 3 / 41 | +20.6% |
| MODE=1: independent 288 tiles (own pyramid, 3 levels, FSE4 per subband plane per tile) | 103 894 189 | +3.34% | 5 / 41 | +16.6% |
| MODE=2: whole-image pyramid, FSE4 per (tile region, subband, plane); levels with region < 32 one stream | 103 726 857 | +3.17% | 5 / 41 | +16.7% |

Tile size, MODE=1, total: 576 → 9.179 bpp, 288 → 9.088, 144 → 9.120, 96 → 9.137. TS=64 gives 9.016, but that is
no wavelet at all (levels() stops at once): MED + FSE4 per 64×64 tile beats every pyramid base here
(vita-vilcina 8.078 vs 8.694 bpp with the pyramid). Round trip byte-exact everywhere.

256×256 tiles (MODE=1, env MINS = stop when the short side is ≤ MINS), CLIC valid total, J2K = 8.795 bpp:

| levels in a 256 tile | bpp | vs J2K | vita-vilcina |
|---|---|---|---|
| 1 (LL 128) | 9.072 | +3.15% | |
| 2 (LL 64) | 9.073 | +3.16% | 8.617 |
| 3 (LL 32) | 9.098 | +3.44% | 8.689 |
| 4 (LL 16) | 9.129 | +3.79% | 8.731 |
| 0 (MED only) | 9.010 | +2.44% | 8.088 |

Without contexts every extra level costs; one table per subband plane cannot use what the pyramid gives.

Cost per level, 256 tiles, LL 64 (STAT=1; level 1 = finest details, 2 = 64×64 bands, ~4000 symbols per stream):

| level | streams' bits/sym over order-0 entropy | of it NCount header |
|---|---|---|
| 2 (64×64, 4005 sym) | Y +4.6…6.1%, chroma +2.7…3.4% | Y 3.5…5.1%, chroma 1.8…2.4% |
| 1 (128×128, 14.7 K sym) | Y +1.3…1.7%, chroma +0.8…0.9% | Y 0.7…0.9%, chroma 0.4…0.5% |

Over the whole file FSE costs 1.93% above the order-0 entropy of its own streams (headers 1.30%; the 64×64 level alone
1.09%); whole image without tiles: 0.63% (headers 0.20%). Even an ideal coder with no header would be at
101 711 477 bytes = +1.16% vs J2K. One stream for the three detail bands of a small level (MERGEN): 64×64 −0.02%,
also 128×128 +0.3% — the shared histogram costs what the header saves.

MODE=3: whole-image pyramid (all levels), every detail subband cut into TS×TS tiles in its own coordinates, one FSE4
stream per (band tile, plane), CLIC valid total vs J2K: TS 512 +5.90%, 256 +4.21%, 128 +3.09%, 96 +2.96%,
64 +2.73% (9.035 bpp; best pyramid base so far, still behind MED + FSE4 on 256 tiles, +2.44%).

Speed, tiles vs whole image (6 large images, 1 thread, best of 7, same run; sandbox, absolute numbers drift ±15% between runs):

| | enc MP/s | dec MP/s | dec ms: FSE4 / rest of entropy stage / transform |
|---|---|---|---|
| whole image | 110–113 | 143–147 | 65 / 12 / 30 |
| independent 256 tiles, LL 64 | 90–97 | 110–115 | 90 / 24 / 22 |
| independent 288 tiles | 88 | 115 | 96 / 16 / 23 |
| MODE=3, 64×64 in every subband | 90 | 108 | 91 / 17 / 36 |

What made the first tile wrapper slow, measured: (1) the LL path was a scalar MED with branches for the borders,
written for a 64×43 LL of the whole image; with 256 tiles LL is 1/16 of all samples. Branchless
median(a, b, a+b−c) with separate first row / column: rest of the entropy stage 40 → 24 ms, same bytes.
(2) FSE4 setup per stream (NCount + decode table): 21 streams per tile, ~5 µs each, +25 ms. Allocating and copying
per tile (now one set of buffers per image, RCT / inverse RCT straight from / into the image, streams read in
place) made no measurable difference. MED-only tiles decode at 57 MP/s: the serial MED chain is ~4.6 ns per sample.

## How different are the levels' histograms (`hist_levels.py`, whole image, full decomposition, 12 CLIC images)

Cost of coding level l with the table of level m, % over its own order-0 entropy (Y HH; other bands alike):
neighbouring levels 1.7–6% (1↔2 is the biggest step: Y 2–6%, chroma 5–16%), two levels apart 5–12%, 1↔5 22–50%.
Level 1 is ~70% of the bits, level 2 ~22%, levels 3–5 together ~8%. Mean |e| of Y HH by level: 3.1, 7.8, 11.4, 14.7, 17.3.

Sharing schemes, entropy loss of the detail bands vs one table per band (44 tables per image):
levels ≥ 3 share per orientation +0.03% (27 tables), levels ≥ 2 share +0.20% (18), HL+LH+HH per level +0.60% (15),
HL+LH+HH and levels ≥ 3 together +0.62% (9), HL+LH+HH and levels ≥ 2 +0.77% (6), one table per orientation +1.86% (9),
one detail table per plane +2.26% (3), U and V share +0.37%.

## Plain Rice with k from the parent (`rice_parent.py`, XDUMP planes, 12 CLIC images, whole image, 5 levels)

Rice bits over the order-0 entropy of one table per band (= FSE without its header); k = bit_length(activity) + offset,
the best offset per band (3 bits in a header); level 5 has no parent (static k):

| level | share of detail bits | static k | k(parent) | k(2·parent + up + left) | k(4·parent + 2·up + up-left + up-right), no left |
|---|---|---|---|---|---|
| 1 C / Y | 39% / 30% | +11.9 / +11.0% | +7.4 / +5.5% | +3.5 / −1.8% | +4.0 / −1.4% |
| 2 C / Y | 13% / 9% | +10.0 / +11.5% | +6.8 / +5.9% | +0.2 / −2.9% | +0.5 / −2.5% |
| 3 C / Y | 4% / 2.5% | +8.2 / +10.5% | +7.2 / +6.7% | −0.8 / −3.2% | −0.6 / −2.7% |
| 4 C / Y | 1% / 0.7% | +7.0 / +8.6% | +7.6 / +7.7% | −0.6 / −2.4% | −0.3 / −1.8% |

Totals: parent only +6.6% (all levels), +7.1% on levels ≥ 3. Parent + row above (rows independent): all levels +0.89%,
levels ≥ 2 −0.76%, levels ≥ 3 −0.86% vs a table per band, with no tables at all. Rice loses on chroma level 1
(2.5 bits/sym, many zeros: a unary bit costs too much there).

Hybrid in the codec (RICE=n: detail levels ≥ n by Rice with k from parent + row above, the rest FSE4), CLIC valid
41 images, total vs J2K, all byte-exact:

| | FSE only | RICE=2 | RICE=3 |
|---|---|---|---|
| whole image | +6.90% | +6.26% | +6.62% |
| independent 256 tiles, LL 64 (2 levels: level 2 has no parent) | +3.16% | +4.08% | |
| independent 288 tiles | +3.34% | +3.75% | |
| MODE=3, 64×64 tiles inside the subbands for FSE | +2.73% | +2.77% | **+2.48%** |
| MODE=3, 96 / 128 | +2.96% / +3.09% | +2.93% / +2.99% | |

Speed (6 images, first naive Rice: scalar activity per coefficient, refill per symbol): whole image dec 136 → 80 MP/s
with RICE=2; MODE=3 64: 96 → 92 MP/s with RICE=3 (enc 88 → 69).

## Parent + row above as the context plane: CTX=n (whole image, full decomposition, no tiles)

Every detail coefficient gets class = min(bit_length((4|parent| + 2|up| + |up-left| + |up-right| + 4) >> 3), n − 1)
(coarsest detail level: (6|up| + |up-left| + |up-right| + 4) >> 3). The class is not coded. The symbols of each class
go to their own FSE4 stream over the full zigzag alphabet (no escape); the decoder unpacks the n streams of a band, then
walks it in raster order and takes the next symbol from the stream of the computed class. No left neighbour: rows
depend only on the row above. LL: MED + FSE4 as before.

CLIC valid, 41 images, all byte-exact:

| | total bytes | vs J2K | better than J2K | worst |
|---|---|---|---|---|
| CTX=4 | 100 721 270 | +0.18% | 20 / 41 | alejandro-escamilla +3.8% |
| **CTX=6** | **100 222 549** | **−0.32%** | 23 / 41 | alejandro-escamilla +3.1% |
| CTX=8 | 100 342 407 | −0.20% | 21 / 41 | |
| CTX=6, class from the parent only (CTXP=1) | 102 634 230 | +2.08% | 7 / 41 | michael-durana +7.0% |
| CTX=6 + Rice on levels ≥ 3 | 100 293 518 | −0.25% | 24 / 41 | |

Speed (6 images, 1 thread, sandbox with AVX-512): base FSE4 enc 111 / dec 150 MP/s; CTX=6 enc 72 / dec 90 MP/s
(dec: FSE4 67 ms, class rows + walk 74 ms, transform 31 ms). The walk uses AVX-512 VBMI2: per class a compress-store
(encoder) / expand-load (decoder) of 32 coefficients (`vpcompressw` / `vpexpandw`); without it a 4-chain scalar walk
(AVX2 build: dec 55 MP/s, same bytes). First versions: scalar walk 43 MP/s.

CTXSW=1 (now the default with CTX): no class streams. One FSE4 bitstream per band; all class tables of the band share
one tableLog, so the 4 interleaved states are valid in every table and each symbol is coded with the table of its
class (encoder backwards with the CState's stateTable / symbolTT switched per symbol, decoder forwards with a flat u32
table per class). Class rows are computed before a row is decoded (no left neighbour), the decoder writes straight
into the band; states are kept in registers, rotated per row. Class rows: AVX-512BW in int16 (scalar / AVX2 otherwise).

CLIC valid 41 images: 100 039 166 bytes, **−0.50% vs J2K**, better on 26 / 41 (class streams: −0.32%: one header
and one stream per band instead of 6).

Speed, 6 images, 1 thread (bytes identical between builds):

| | AVX-512 build: enc / dec MP/s | AVX2 build: enc / dec MP/s |
|---|---|---|
| no context (CTX=0) | 112 / 150 | 119 / 156 |
| class streams + expand / compress walk (CTXSW=0) | 90 / 118 | 59 / 64 |
| table switch inside FSE4 (CTXSW=1) | 72 / 110 | 60 / 84 |

Smaller tables do not buy much: CTXTL=10 instead of 12 is +7% decode speed for +0.8% size.

CTXJ=1: a detail band of Y, U, V in one bitstream (hlc mode 7: Y_i U_i V_i, 4 states per plane = 12 chains). Bytes
−0.004%, speed unchanged (AVX-512 dec 105–111 vs 109–110 MP/s, AVX2 81–82 vs 84–85; encoder 10–15% slower), so off by
default. The decoder is not limited by the state chains but by the single bit reader (every read advances one
bitsConsumed) and the instructions per symbol (class byte, table pointer, entry, shift, store).

Where the context decoder waits (AVX2 build, 6 images, entropy stage of the decoder; base without contexts 66 ms):
switch-table decoder 132 ms; timing probes with wrong output: no bit reads 114–118 ms, one class for every symbol
113–117 ms. The symbol loop is not stalled on the shared bit counter (a 2-deep tree for the 4 bit offsets plus flat
table indexing was slower, 114 vs 126 MP/s, removed); most of the gap was the class rows, which the compiler had
vectorised poorly. AVX2 class row (16 coefficients per step in int16, parent widened by unpacklo / hi): AVX2 build
dec 98 → 119–123 MP/s, enc 81–83 (base 163–169 / 128). Bytes unchanged.

Tried and dropped (AVX2 build, 6 images, dec entropy stage, base 67 ms, context 98.5 ms): flat class tables
(entry = tab[(class << tl) + state] instead of loading the class table pointer) 107.9 ms, slower; parent row widened
once per two child rows 97.3 ms, no measurable gain. For one thread the switch-table FSE4 is at its ceiling: the rest
is the class rows (~15 ms) and the table switch per symbol (~15 ms).

## CLIC 2020 professional train, all 585 images (corpus from clic-palic2, decoded with palic-2), CTX=6

| | total bytes | bpp | vs J2K | better than J2K |
|---|---|---|---|---|
| J2K (OpenJPEG via Pillow, RCT, 6 res.) | 1 472 372 451 | 8.636 | | |
| base, FSE4 per subband plane | 1 582 572 616 | 9.282 | +7.48% | |
| **context, CTX=6, table switch inside FSE4** | **1 467 051 135** | **8.605** | **−0.36%** | 345 / 585 |

Per image: mean −0.19%, median −0.29%, from −4.3% (maria-victoria-heredia-reyes-20882) to +16.0%
(sergio-rola-38758: a façade of fine horizontal ribs; next worst alexander-shustov-63 +5.6%, vadim-sherbakov-68
+5.1%). All 585 byte-exact. Files: clictrain_{ctx6,base,j2k}.txt.

## Argon: class known before the band (PRECTX), 2026-11-28

Request `argon_brief.md` (v2), answer on Drive (`2026-11-28_argon_wavelet_ctx_v1`), code in `argon_2026-11-28/`
(`pyr53_tiles_prectx.cpp` + `pyr53_fse4x_prectx.cpp`, build with this folder's pyr53.cpp / xf16.h). Class from own
parent interpolated inside the 2×2 quad by the child's phase (nearest parent neighbours), the other two orientations'
parents the same way, already decoded same-level siblings smoothed 3×3, for U / V also |Y| of the same band
(PRECTX=2); 10 half-octave classes. No row above, no left neighbour: all classes of a band are known before it.

Checked here (same binaries, byte-exact on all):

| | 12 images | CLIC valid 41 | CLIC train 585 |
|---|---|---|---|
| CTX=6 (parent + row above) vs J2K | −0.60% | −0.50% | −0.36% |
| **PRECTX=2, CTX=10** vs J2K | **−2.35%** | **−2.46%** (40 / 41 better) | **−2.30%** (536 / 585 better) |

Worst train image still sergio-rola-38758 (+15.4%): LH along the ribs, values nearly constant along the row
(r = +0.98); Argon proposes a per-band 1-bit "difference along the edge" mode (v[x] − v[x−1], prefix sum on decode).
Prototype decodes slowly (nc passes over every row to gather the class streams); a one-pass gather is needed.

PRECTX in the codec (`pyr53_fse4x.cpp`): Argon's classes, one fused pass per row (AVX2 16 children per step + the same
integers in a scalar element function for edges), coded either with the table switch inside FSE4 (CTXSW=1, one stream
per band) or as Argon's class streams (CTXSW=0; bytes identical to his prototype). 12 images: CTXSW=1 32 249 407 B
(−2.52% vs J2K), CTXSW=0 32 307 276 B. Speed, 6 images, 1 thread (enc / dec MP/s):

| | AVX2 build | AVX-512 build |
|---|---|---|
| CTX=0 | 125–136 / 169–189 | 121–128 / 166–175 |
| CTX=6 (row above) | 80–86 / 127–134 | 79–84 / 127–133 |
| PRECTX=2 CTX=10, table switch | 56–64 / 75–83 | 56–61 / 77–83 |
| PRECTX=2 CTX=10, class streams | 52–56 / 63–67 | 62–66 / 83–91 |

The class row is the cost: ~190 vector ops per 16 coefficients (15 loads with |v| and clamp, three 3×3 crosses,
blend, 9 compares), 1.4–1.8 ns per coefficient in isolation; ten class tables of tableLog 12 (160 KB) add L1 misses
(CTXTL=11: +0.09% size, −10 ms). A mirror of |v| per band (to skip the repeated abs) did not help and was removed.

## QUADCTX=1: one context per 2×2 quad (Argon, 29.11, frozen base)

Argon's base (`argon_2026-11-29_quadctx1/`, patch against c69b411; dead-end QUADCTX=2/3/4 stripped). One class per
2×2 quad of children from the 3×3-smoothed ParCache of the parent level (computed once per level, no row-to-row
dependency); the four children are decoded in the four FSE4 lanes with one table pointer, and unzz16 is folded into
the top 12 signed bits of the decode table entry (`build_dtable_unzz`). Old modes give the same bytes as before.

Claude's check, 12 CLIC images, 1 thread AVX2, TS=100000, REPS=5, Xeon 2.3 GHz (bytes identical to Argon's in every
row; scalar `-DPYR53_FASTCTX_SCALAR` build: same 32 712 385 B). J2K = 33 083 133 B.

| mode | bytes | vs J2K | enc MP/s | dec MP/s |
|---|---|---|---|---|
| CTX=0 | 35 453 758 | +7.17% | 135 | 188 |
| **QUADCTX=1 CTX=8 CTXTL=10 (base)** | **32 712 385** | **−1.12%** | **120** (v2) | **176** |
| QUADCTX=1 CTX=8 CTXTL=11 | 32 587 430 | −1.50% | 124 (v2) | 163 |
| QUADCTX=1 CTX=10 CTXTL=11 | 32 543 729 | −1.63% | 118 (v2) | 160 |
| PRECTX=1 FASTCTX=13 CTX=10 CTXTL=11 | 32 316 459 | −2.32% | 80 | 130 |
| PRECTX=1 FASTCTX=8 CTX=10 CTXTL=11 | 32 277 817 | −2.43% | 79 | 125 |

Encoder v2 (Argon): one fused AVX2 pass packs 8 quads, scans escapes with one max and builds the per-quad histogram
(1 class byte per quad instead of per pixel); the 4-lane FSE4 encoder keeps its states in registers with one table
lookup per quad. Same bytes as v1 (12 CLIC and odd crops 701×333, 60×59, 33×17, 1001×776; scalar build too).
Claude, REPS=5, encode MP/s v1 → v2: CTX=8 TL=10 81 → 120, CTX=8 TL=11 77 → 124, CTX=10 TL=11 56–77 → 118
(this machine is noisy: decode of the same build moves 163–187 between runs).

Decode of the base is 94% of CTX=0 while still beating J2K. QUADCTX and FASTCTX are two points of one front:
+1.2% bytes for +35% decode speed.

**Default since 29.11 (Vladimir):** with no entropy-mode flag in the environment the codec runs QUADCTX=1 CTX=8
CTXTL=10. Any of CTX, QUADCTX, PRECTX, FASTCTX, FASTRICE, RICE, CTXJ, CTXP, MERGEN switches the preset off, so older
command lines give the same bytes as before (checked: CTX=0, CTX=6, PRECTX=2 CTX=10, F13, QUADCTX TL=11, MODE=1/2/3
tiles). The plain one-table-per-band line is now `CTX=0`.

CLIC train, 59 images (every 10th .pln of clic-palic2 `color/`, unpacked by palic-2; 1 thread `taskset -c 0`, AVX2,
REPS=3, bad=0 on all 59; J2K per file from `clictrain_j2k.txt`; run reported by Vladimir, arithmetic checked by Claude):

| codec | bytes | bpp | vs J2K (wins) | vs .pln (wins) | enc MP/s | dec MP/s |
|---|---|---|---|---|---|---|
| J2K OpenJPEG | 136 565 119 | 8.542 | 0.00% | −0.01% | ~2.9 | ~3.4 |
| PALIC-2 (.pln, tile 288) | 136 578 873 | 8.543 | +0.01% | 0.00% | 126.6 | 148.2 |
| pyr53 CTX=0 | 146 153 842 | 9.142 | +7.02% (1/59) | +7.01% (4/59) | 111.7 | 166.3 |
| **pyr53 QUADCTX=1 CTX=8 TL=10 (default)** | **134 290 678** | **8.400** | **−1.67% (55/59)** | **−1.68% (45/59)** | **98.0** | **160.0** |
| pyr53 QUADCTX=1 CTX=8 TL=11 | 133 853 623 | 8.372 | −1.99% (56/59) | −2.00% (46/59) | 99.5 | 153.3 |
| pyr53 QUADCTX=1 CTX=10 TL=11 | 133 775 531 | 8.367 | −2.04% (56/59) | −2.05% (47/59) | 96.8 | 148.3 |

Default vs .pln: from −6.48% (noah-basle-25980) to +7.25% (ezra-jeffrey-87323); decode 8% faster than .pln.
Rejected by Argon (12 CLIC): QUADCTX=2 (17-symbol FSE + raw Rice mantissas) −1.08…−1.35% at 93–97 MP/s;
QUADCTX=3 (256-symbol quad alphabet) 61–72 MP/s; QUADCTX=4 (zero mask) −0.04…−0.14% for −13…−38% decode.

## Why the pyramid runs to the end (LL ≤ 64) and LL is not handed to a strong DPCM coder (`ll_stop.py`, 29.11)

Question (Vladimir): stop the 5/3 at some level and code that LL with our best per-pixel coder instead of more levels?
Codec at the default (QUADCTX), 12 CLIC, MINS = stop when the short side of LL ≤ MINS; the LL is coded now by MED +
one FSE4 table. `ll_stop.py` takes the XDUMP planes at the same MINS and prices that LL under JPEG-LS (LOCO-I regular
mode: MED + 365 gradient contexts + bias cancellation + adaptive Golomb, real bits) as the strong DPCM; calibration:
on the full image it gives 33 153 268 B = +0.21% vs J2K, where PALIC-2 is (+0.01% vs J2K on CLIC train 59).
`loco0` = the same contexts with free static per-context tables (ideal, optimistic bound).

| MINS (levels) | LL share | codec as is | LL by JPEG-LS | LL by ideal loco0 |
|---|---|---|---|---|
| 64 (5, default) | 0.2% | 32 712 385 (0) | — | — |
| 128 (4) | 0.7% | +0.06% | +0.04% | −0.13% |
| 256 (3) | 2.8% | +0.52% | +0.35% | +0.05% |
| 512 (2) | 10% | +2.79% | +2.02% | +1.47% |
| no pyramid (0) | 100% | +8.66% | +1.35% | −3.40% |

- A realistic strong DPCM saves 2–8% of the LL bits over MED + one table (Y 0.7 → 8.8%, chroma 3 → 6% as the LL gets
  larger), while each level we skip makes the LL 4× bigger and its pixels 2^k apart (MED residual of Y: 6.06 b/px at
  LL 128, 5.79 at 256, 5.42 at 512, 4.15 full). The detail levels with QUADCTX cost less than what the DPCM saves on
  the bigger LL at every depth: stopping early always loses.
- At the default depth the LL is 0.2% of the file: even a free LL coder would win ≤ 0.2%. The LL coder does not matter.
- Speed goes the same way: the LL is the scalar part (decode 130 MP/s at MINS 64, 115 at 512, 52 with no pyramid).
- Only the ideal static bound on the full image (no pyramid, free per-context tables, i.e. a CALIC-class adaptive
  arithmetic coder after learning) is below the pyramid (−3.4%). That is not measured with a real coder and would be a
  serial per-pixel arithmetic coder, far from our speed target; noted as the one direction where per-pixel coding is
  not dominated.

## Next

- Header: small images still pay ~1% for 64 tables; fewer classes for small images, or PALIC-style windows.
- Contexts: add sign / bias handling and per-level scale; try prediction of HH from neighbours (the predict-only
  pyramid study showed −1…−3% vs MED with richer contexts).
- Speed: interleaved rANS states, row-parallel detail decoding (context uses left neighbour now — drop it or keep).
- Corpus: 585 CLIC through the bot, against OpenJPEG and our MED line.

## База v3 (Аргон + Владимир, 30.11): L1d in-place + хвост LL e25

Отчёт: Google Drive from_argon/2026-11-30_argon_pyr53_base_v3.md, код — `2026-11-30_argon_pyr53_base_code_v3.zip` (файлы здесь: `pyr53_tiles.cpp`, `pyr53_fse4x.cpp`, `pyr53.cpp`, `ll_l1e25.h`).

- `LLIP=1`: при w·h ≤ 16384 плоскость перепаковывается в плотный буфер L1d, 5/3 дальше in-place.
- `MAXA=4096`: основная пирамида QUADCTX останавливается по площади w·h ≤ 4096 (не по короткой стороне).
- `LLE25=1`: хвост LL — 5/3 до min(w,h) ≤ 4, затем Хаар до 1×1, алфавит e25, один класс, FSE4 TL ≤ 8, без MED и без статических таблиц.
- `LLE25=0 LLIP=0 MINS=64` — побайтно база v2.

Проверка Claude (песочница, 1 поток AVX2, clang, байты совпали с Аргоном где он мерил):

| набор | v2 | v3 | Δ |
|---|---|---|---|
| 12 CLIC valid | 32 712 385 | 32 708 602 | −3 783 (−0,012%) |
| 12 CLIC valid, TS=288 | 33 410 215 (Аргон) | 33 331 077 | −0,24% |
| CLIC valid 41 | 98 930 299 | 98 915 945 | −14 354 (−0,015%) |
| CLIC train 59 | 134 290 678 | 134 269 519 | −21 159 (−0,016%) |

Круговая проверка: 12 + 41 + 59 картинок и 16 обрезков (1×1 … 2048×9) при TS=100000 и 288 — все ok. Скорость в одном прогоне (12, REPS=3, два круга): декод 126/131 → 134/133 MP/s, кодер 87/91 → 93/91 — в пределах шума песочницы, не хуже.

**Отличие от правила 01g:** старые командные строки с флагами режима (CTX=0, PRECTX=2 CTX=10, F13) в v3 дают **другие** байты (у всех −3 783 на 12): новый хвост LL включён во всех режимах, а не только в пресете. Прежние байты — только с `LLE25=0 LLIP=0 MINS=64`.

Ответ Аргона на задание 3 (хаффман-кодеки на LL 5/3, миниатюра ≤ 128): from_argon/2026-11-30_argon_ll53_huff_v1.md, код — `argon_2026-11-30_ll53_huff/`. Лучший W53-HUF64-v2 (5/3 до ≤ 2 + статический Хаффман, 64 контекста): 12 valid 221 815 B (ниже порога X* = 225 894), valid 41 822 476 B (выше X* = 809 093 на 1,65%); в pyr53 не встраивался.

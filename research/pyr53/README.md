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

## Base line: one FSE table per subband plane (`BASE=1 FSE=1`)

No context at all: one table per subband of every level (LL, then HL/LH/HH × levels) and per colour plane;
`FSE=1` switches the entropy stage from rANS to a plain tANS (FSE construction, L = 4096 states, same 12-bit
frequencies). bpp, 1 thread, timings noisy (2 shared vCPU):

| image | context + rANS | context + FSE | base + rANS | base + FSE | J2K |
|---|---|---|---|---|---|
| boards | 12.530 (dec 9.0 MP/s) | 12.530 (8.7) | 13.474 (22.8) | 13.474 (17.1) | 12.821 |
| water | 9.884 (10.2) | 9.884 (9.0) | 10.434 (27.9) | 10.434 (20.7) | 10.100 |
| strawberry | 10.974 (10.4) | 10.975 (10.8) | 11.797 (15.7) | 11.798 (17.9) | 11.296 |
| tattoo man | 9.368 (11.2) | 9.368 (13.0) | 9.568 (24.7) | 9.568 (21.7) | 9.624 |
| tattoo crop | 13.739 | 13.738 | 13.861 | 13.861 | 13.697 |

- The base loses to J2K by 3–5% on photos (wins only on the dark tattoo man): EBCOT's neighbour contexts are worth
  more than per-subband tables. The context version is 4.5–7% smaller than the base.
- FSE and rANS give the same size (±0.002 bpp). This FSE is naive (bit reader per symbol, one state, encoder
  collects bit chunks and reverses them) and is not faster than the one-state rANS yet.
- Without the context computation the decoder is ~2× faster: context = about half of the decode time now.

## Next

- Header: small images still pay ~1% for 64 tables; fewer classes for small images, or PALIC-style windows.
- Contexts: add sign / bias handling and per-level scale; try prediction of HH from neighbours (the predict-only
  pyramid study showed −1…−3% vs MED with richer contexts).
- Speed: interleaved rANS states, row-parallel detail decoding (context uses left neighbour now — drop it or keep).
- Corpus: 585 CLIC through the bot, against OpenJPEG and our MED line.

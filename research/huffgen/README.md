# Huffman generations of the lab, one table (2026-11-29)

Every Huffman codec generation of the lab on one set, one core (`taskset -c 1`), sandbox Xeon (AVX-512, noisy).
Set: CLIC 2020 professional train, every 10th .pln of clic-palic2 `color/` in sorted order (59 images, 127 901 170 px;
the same set as llcomp q7ctx research/pyr53 "train 59"), decoded with palic-2. Control: CLIC valid 41 (bytes only).

Speed: 3 rounds in alternating order, best of 3 reps inside a round, median of rounds; MP/s = MB/s of RGB / 3.
Bytes identical in all rounds, round trip ok everywhere.

Caveat: train 59 is training data for the PLR qh tables (147 CLIC, every 4th) and R8F4/R8F5 (all 585).

## Binaries (clang 18, -O3 -march=native)

| name | source | build |
|---|---|---|
| PLR-qh1 | plt2 89ba2f2 (first QH PLR, 12.11) | palic-2/palic2r.cpp + third_party/fse C objects, -DFSEU16_MAX_SYMBOL_VALUE=1023 -DPLN_SSE |
| PLR-fast | plt2 a7249ce (Fable speed-ups) | same |
| PLR / PLS -s / PLK -k / RLK -k=rlk | plt2 ctx5 d41226d | same |
| E6 / E7 / E8 | llrice rlh7 5ab1398, -DLLRICE_ENGINE=6/7/8 -DCODER=3 | bench.cpp |
| R8F1 | llrice e95ceb2 (fNBLI colour) | bench.cpp, -DLLRICE_ENGINE=9 -DCODER=3 |
| R8F2 / R8F3 / R8F4 / R8F5 | llrice 8a3eade / 4358bc5 / 1c440de / 5ab1398 | same |
| pyr53 (FSE, reference) | llcomp q7ctx research/pyr53, pyr53_tiles.cpp, default | build_fse4.sh |

Not built: plt2 pls-probe-2 (new screen tables; does not build with clang: v16u init at palic2r.cpp:829; photo tables unchanged).

## Run

`run.sh IMGDIR LOG 3`, then `python3 table.py LOG IMGDIR ../pyr53/clictrain_j2k.txt <clic-palic2>/color`.

## Result (train 59)

59 images, 127901170 px; J2K 8.5419 bpp, PALIC-2 .pln 8.5428 bpp

| codec | bpp | vs J2K | enc MP/s | dec MP/s | rounds | round trip |
|---|---|---|---|---|---|---|
| PLR-qh1 | 8.4607 | -0.95% | 52.4 (51–53) | 62.3 (60–62) | 3 | ok |
| PLR-fast | 8.4168 | -1.46% | 218.3 (197–221) | 96.6 (89–99) | 3 | ok |
| PLR | 8.4168 | -1.46% | 207.0 (201–226) | 92.9 (91–103) | 3 | ok |
| PLS | 8.4155 | -1.48% | 196.8 (194–198) | 95.3 (92–96) | 3 | ok |
| PLK | 8.4391 | -1.20% | 179.5 (175–192) | 86.3 (85–90) | 3 | ok |
| RLK | 9.3236 | +9.15% | 60.9 (56–61) | 37.1 (34–37) | 3 | ok |
| E6 | 8.5670 | +0.29% | 47.1 (45–48) | 29.3 (28–31) | 3 | ok |
| E7 | 8.5878 | +0.54% | 42.2 (42–45) | 27.6 (27–29) | 3 | ok |
| E8 | 8.5528 | +0.13% | 42.8 (43–44) | 26.4 (26–27) | 3 | ok |
| R8F1 | 8.5155 | -0.31% | 54.3 (52–56) | 57.1 (54–59) | 3 | ok |
| R8F2 | 8.5258 | -0.19% | 60.1 (58–61) | 66.6 (61–67) | 3 | ok |
| R8F3 | 8.5145 | -0.32% | 44.6 (44–45) | 86.8 (87–88) | 3 | ok |
| R8F4 | 8.4689 | -0.85% | 96.7 (94–111) | 90.4 (90–104) | 3 | ok |
| R8F5 | 8.4315 | -1.29% | 109.3 (105–110) | 103.8 (101–106) | 3 | ok |
| pyr53 | 8.3997 | -1.67% | 101.6 (100–106) | 152.5 (151–158) | 3 | ok |

## Control: valid 41, bpp (J2K 8.7951)

```
PLR-qh1	8.7704 bpp
PLR-fast	8.7265 bpp
PLR	8.7265 bpp
PLS	8.7226 bpp
PLK	8.7379 bpp
RLK	9.7325 bpp
E6	8.8756 bpp
E7	8.8989 bpp
E8	8.8597 bpp
R8F1	8.7979 bpp
R8F2	8.8073 bpp
R8F3	8.8331 bpp
R8F4	8.7799 bpp
R8F5	8.7447 bpp
pyr53	bytes 98930299 px 91451931
```

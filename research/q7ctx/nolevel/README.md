# q7 without the level axis: 8-group map

Question: drop the level (max3 of the row-above zigzag errors) from the q7 context,
keep only the gradient geometry (LUT1 class × qd' = 84 keys per plane) and fold it into 8 groups.

## Map

`q7_nolevel_g8_map.json`: key = `cls*7 + qd' + 3` (cls and flip exactly as `ctx_group` in qwen.inc,
flat sector flips on qd<0), value = group 0..7, separate for Y and shared U/V.
Trained by 1-D DP: keys sorted by mean |e|, split into 8 contiguous segments minimizing the sum of
segment entropies. Training set (small, 6 images from Google Drive: datasets/CLIC valid):
ales-krivec-15949, jason-briscoe-149782, veeterzy-82537, its L/R halves, jeremy-cai-1174 R half.
The same DP with level reproduces LUT2_G8 (585 CLIC) within ±0.4%, so the method is sane.

## Files

- `dump3.cpp`: per image / plane / key84 / level / z histogram (build like ../escape/dump.cpp, -march=native).
- `grp.py`: DP grouping with and without level, entropy on test images (per-image static models).
- `shares.py`: group shares and mean |e| on the test images.
- `straw.py`: writes the map json and applies it to veeterzy-82537 (strawberry).

## Results (bits/symbol, static per-image model per group)

| image | plane | LUT2_G8 (with level) | 8 groups without level | Δ |
|---|---|---|---|---|
| alexander-shustov-73 R (boards) | Y | 5.347 | 5.413 | +0.85% (vs DP with level) |
| clem-onojeghuo-33741 L (water) | Y | 3.521 | 3.523 | +0.26% |
| boards | UV | 3.468 | 3.520 | +1.44% |
| water | UV | 3.147 | 3.166 | +0.65% |
| veeterzy-82537 (strawberry, in training set) | Y | 4.154 | 4.181 | +0.63% |
| strawberry | UV | 3.475 | 3.517 | +1.20% |

Without level the groups collapse on textures: boards Y top-2 groups hold 76% of symbols (55% with level),
effective number of groups 4.3 (5.4). Mean |e| per group stops being monotonic on unseen images:
the row-above error is the image-adaptive noise estimate, geometry alone does not transfer.

## Side findings (same session, escape/sign analysis)

- Sign after the context flip `s = sgn(ga)`: the flip itself is worth 0.2–0.34% per plane.
- Water: residual skew is a pure shift (d = −5 for Y g7); boards: the minus branch is the plus branch
  scaled by r ≈ 0.885 in |e| (log-odds linear in |e|).
- A per-class sign probability, class c = bit_length(|e|) (0,1,2,3,4–7,8–15,16–31,32–63,64+),
  gets within 0.004–0.012% of the ideal per-|e| sign cost; raw sign costs 0.18–0.27% per plane.

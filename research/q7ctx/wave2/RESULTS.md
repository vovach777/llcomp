# Wavefront decoder, round 2: symbol stream layouts (Qwen agent, 2026-11-27)

Every variant has ablations ("turned off -> time changed"), no dead code. Byte-exact on Kodak, screens and
crops (868 M checks on the agent's machine; Claude re-ran 50 M checks: 0 mismatches).

Layouts: C = z in decode order (lower bound, now honest); A = 16 queues per row; B/2 = shared queues per
half-wave (vpconflictd); D1 = queues per row x group with the 8 x 32 cursors in registers; D2 = one stream in
wave order, the group selects the model (stub: z = TAB[group][raw], 2 gathers); D2r = D2 with the model as a
permutation inside 32-symbol blocks, 8 zmm, 4 vpermi2w + 3 blends, no gather (stub, not a 512-symbol model).

ns/px, Kodak 24 (agent: Xeon model 173, 9.4 Mpx; Claude: Xeon 2.3 GHz, Kodak 500x500):

| variant | agent | x C | Claude |
|---|---|---|---|
| C (honest) | 2.648 | 1.00 | 2.259 |
| A | 5.946 | 2.25 | 5.169 |
| B/2 | 7.664 | 2.89 | 6.394 |
| D1 | 6.219 | 2.35 | 4.968 |
| D2 | 4.551 | 1.72 | 3.779 |
| **D2r** | **3.983** | **1.50** | **3.395** |
| C, gather map | 2.805 | 1.06 | 2.504 |
| 16 lanes, C | 3.649 | 1.38 | 3.645 |
| encoder 32, raster | 1.589 | 0.60 | 1.361 |
| ablation C: map off | 1.428 | 0.54 | 1.203 |

- D1 does not pay: 16 cursor registers spill (257 instr / 67 stack accesses per step vs 143 / 17 for C).
- D2 (one stream in wave order, model per group) is the format candidate; keeping the model lookup in
  registers (D2r) is worth another 12%.
- The context map is ~46% of the honest decode step (critical path); the model lookup is of the same size.
- Not done: D3, a real rANS step per lane (rc64 rans16x16 is the starting point).

Note (2026-11-27): `sgnv` here returns 0 for g < 0 (MED sign bug, found in round 3); timings are unaffected, symbol statistics differ. Fixed in wave3/.

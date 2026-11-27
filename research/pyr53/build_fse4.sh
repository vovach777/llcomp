#!/bin/sh
# FSE sources: plt2/third_party/fse (vendored FiniteStateEntropy), FSEU16_MAX_SYMBOL_VALUE=1023 as fse_huf in plt2/palic-ctx.
PLT2=${PLT2:-../../../plt2}
F=$PLT2/third_party/fse
OUT=${OUT:-pyr53_fse4}
SRC=${SRC:-pyr53_fse4.cpp}
for c in entropy_common fse_compress fse_decompress fseU16 hist debug; do gcc -O3 -march=native -DFSEU16_MAX_SYMBOL_VALUE=1023 -c $F/$c.c -I$F -o /tmp/pyr53_$c.o || exit 1; done
g++ -O3 -march=native -std=c++17 -DFSEU16_MAX_SYMBOL_VALUE=1023 $SRC -I$F /tmp/pyr53_entropy_common.o /tmp/pyr53_fse_compress.o /tmp/pyr53_fse_decompress.o /tmp/pyr53_fseU16.o /tmp/pyr53_hist.o /tmp/pyr53_debug.o -o $OUT

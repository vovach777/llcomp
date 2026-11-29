#!/bin/bash
# usage: ll_cost.sh DIR_OF_PPM  (needs ./bin = pyr53_tiles build, or set PYR53=path)
# T64 = file bytes at default MINS=64; T128 = at MINS=128 (LL coded MED+FSE); L128 = LL bytes inside T128
# (file minus QSTAT level bytes); threshold X* = L128 - (T128 - T64): a new LL128 coder pays off only below X*.
d=$1; t64=0; t128=0; ll=0; bad=0
for f in $d/*.ppm; do
  a=$(cd $d && TS=100000 REPS=1 ${PYR53:-$(pwd)/bin} $(basename $f) 2>&1)
  b=$(cd $d && QSTAT=1 TS=100000 REPS=1 MINS=128 ${PYR53:-$(pwd)/bin} $(basename $f) 2>&1)
  x=$(echo "$a" | awk '/ok=/{for(i=1;i<=NF;i++) if($i=="bytes") print $(i-1)}'); y=$(echo "$b" | awk '/ok=/{for(i=1;i<=NF;i++) if($i=="bytes") print $(i-1)}'); lev=$(echo "$b" | awk '/^QSTAT [0-9]/{s+=$4} END{print s}')
  echo "$a$b" | grep -q "ok=0" && bad=$((bad+1))
  t64=$((t64+x)); t128=$((t128+y)); ll=$((ll+y-lev))
done
echo "T64 $t64 T128 $t128 L128 $ll threshold $((ll-(t128-t64))) bad=$bad"

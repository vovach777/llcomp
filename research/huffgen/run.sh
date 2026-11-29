#!/bin/bash
# Huffman generations of the lab on one set, one core, 3 rounds in alternating order, best of R reps inside a round.
# usage: run.sh IMGDIR OUTLOG [R]   (binaries in $BIN, see README.md for how each is built)
D=$1; LOG=$2; R=${3:-3}; BIN=${BIN:-/home/claude/bin/h}; CPU=${CPU:-1}
cfg=( "PLR-qh1|p2r_qh1|" "PLR-fast|p2r_fast|" "PLR|p2r_ctx5|" "PLS|p2r_ctx5|-s" "PLK|p2r_ctx5|-k" "RLK|p2r_ctx5|-k=rlk"
      "E6|llr_E6|" "E7|llr_E7|" "E8|llr_E8|" "R8F1|llr_R8F1|" "R8F2|llr_R8F2|" "R8F3|llr_R8F3|" "R8F4|llr_R8F4|" "R8F5|llr_R8F5|" "pyr53|pyr53|" )
n=${#cfg[@]}; : > $LOG
for round in 0 1 2; do
  for ((j=0;j<n;j++)); do
    case $round in 0) i=$j;; 1) i=$((n-1-j));; 2) i=$(( (j*7+3) % n ));; esac
    IFS='|' read name b fl <<< "${cfg[$i]}"
    case $b in
      p2r_*) out=$(taskset -c $CPU $BIN/$b bench $D -r $R $fl 2>&1 | grep '^TOTAL');;
      llr_*) out=$(taskset -c $CPU $BIN/$b $D -r $R 2>&1 | grep '^TOTAL');;
      pyr53) out=$(cd $D && TS=100000 REPS=$R taskset -c $CPU /home/claude/bin/pyr53 *.ppm 2>&1 | perl -ne 'if(/ (\d+)x(\d+) .*ok=(\d).*enc xf ([\d.]+) \+ ent ([\d.]+) ms.*dec ent ([\d.]+) .*\+ xf ([\d.]+) ms/){$p+=$1*$2;$bad++ if $3!=1;$e+=$4+$5;$d+=$6+$7} if(/^TOTAL .*-> (\d+) bytes/){$b=$1} END{printf "TOTAL bytes %d px %d enc %.1f dec %.1f MP/s %s\n",$b,$p,$p/$e/1e3,$p/$d/1e3,$bad?"MISMATCH":"all ok"}');;
    esac
    echo "$round $name $out" | tee -a $LOG
  done
done

#!/bin/sh
# usage: run_bench.sh BIN (env passes flags; IMG=dir of .ppm, default /home/claude/c12 = "our 12" CLIC valid)
# prints total bytes, bad count, mean enc/dec MP/s
B=$1; shift
D=${IMG:-/home/claude/c12}
TS=100000 REPS=${REPS:-5} $B $D/*.ppm 2>&1 | awk '/ok=/{for(i=1;i<=NF;i++){if($i=="bytes")b+=$(i-1); if($i ~ /^ok=/){if($i!="ok=1")bad++} if($i=="MP/s"){m[++k]=$(i-1)}} e+=m[k-1]; d+=m[k]; n++; k=0} END{printf "%d B bad=%d enc %.1f dec %.1f MP/s (n=%d)\n",b,bad,e/n,d/n,n}'

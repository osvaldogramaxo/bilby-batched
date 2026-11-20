#!/bin/bash
# Solo, then 2 packed copies, on the same GPU (one job): pack.sh 1 in solo/, pack.sh 2 in packed2/.
set -u
P=${PILOT_DIR:-$(dirname "$(readlink -f "$0")")}
echo "$(hostname)"
(cd solo && echo "== solo" && $P/pack.sh 1 "$@")
(cd packed2 && echo "== packed2" && $P/pack.sh 2 "$@")

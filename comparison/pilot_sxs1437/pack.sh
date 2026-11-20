#!/bin/bash
# Usage: pack.sh N <run.sh args...>. Runs N copies of run.sh at once on the job's one GPU, each in its
# own copy_<i>/ (the script deletes its outdir), and logs GPU use every 5 s to dmon.log.
set -u
HERE=${PILOT_DIR:-$(dirname "$(readlink -f "$0")")}
N=$1; shift
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi dmon -s um -d 5 > dmon.log 2>&1 &
DMON=$!
t0=$(date +%s)
for i in $(seq 1 "$N"); do
    mkdir -p copy_$i
    (cd copy_$i && $HERE/run.sh "$@" > run.log 2>&1; echo "copy $i exit $? at $(( $(date +%s) - t0 )) s") &
done
wait $(jobs -p | grep -v "^$DMON$")
kill $DMON
grep -h "ln BF" copy_*/run.log

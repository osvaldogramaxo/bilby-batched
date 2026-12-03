#!/bin/bash
# Batched pocoMC PE of the SXS:BBH:1437 injection (see run.py). Usage: run.sh <run.py args...>
set -euo pipefail
REPO=/lustre/ific.uv.es/ml/uv098/osvaldogramaxo/DANSur_HM_release
BT=/lustre/ific.uv.es/ml/uv098/osvaldogramaxo/bilby_batched
VENV=$(mktemp -d)/venv
trap 'rm -rf "$(dirname "$VENV")"' EXIT
uv venv -q -p 3.12 "$VENV"
# pyspherical: imported by dansur.utils but not declared; astropy 8 rejects the script's Ob0=None
VIRTUAL_ENV="$VENV" uv pip install -q --torch-backend=cu126 "${REPO}[bilby,train]" "${BT}[pocomc,nessai]" pyspherical "astropy<8"
if [[ "$*" == *NRHybSur3dq8* ]]; then  # don't download the 203 MB surrogate again
    DL="$VENV"/lib/python3.12/site-packages/gwsurrogate/surrogate_downloads
    mkdir -p "$DL" && cp "$REPO"/.venv/lib/python3.12/site-packages/gwsurrogate/surrogate_downloads/NRHybSur3dq8.h5 "$DL"/
fi
"$VENV/bin/python" -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU', flush=True)"
echo "$(hostname) $(lscpu | sed -n 's/^Model name: *//p')"
export NUMBA_NUM_THREADS=1
"$VENV/bin/python" -u "${SCRIPT:-${PILOT_DIR:-$(dirname "$(readlink -f "$0")")}/run.py}" \
    --sxs-id SXS:BBH:1437 --inj-distance 1000 --seed 1437 --sampler pocomc "$@"

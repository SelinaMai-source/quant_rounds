#!/usr/bin/env bash
set -eu
umask 077
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B -c 'import zyquant; print(zyquant.__version__)'
if [ -z "$(printenv READ_ONLY_PANEL || true)" ] || [ ! -d "$READ_ONLY_PANEL" ]; then
    echo "Set READ_ONLY_PANEL to the frozen read-only export directory." >&2
    exit 2
fi
mkdir -p ../../result/round47/private
ROUND47_OUTPUT="$(mktemp -d "$PWD/../../result/round47/private/replay.XXXXXXXX")"
export ROUND47_OUTPUT
echo "Output directory $ROUND47_OUTPUT"
python -Bu train.py
python -Bu residual.py
python -Bu backtest.py main 21
python -Bu check_main.py
python -Bu direct.py
python -Bu history.py older phase resets
python -Bu analysis.py stress finish
python -Bu report.py
python -Bu summary.py

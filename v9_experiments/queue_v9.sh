set -euo pipefail
cd /root/autodl-tmp/scsa_work/v9_experiments
export SCSA_WORK=/root/autodl-tmp/scsa_work SCSA_CODE=/root/autodl-tmp/scsa
source $SCSA_CODE/server/env.sh
export PYTHONPATH=$PWD/deps:$PYTHONPATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DECODE_VERSION=4 STATIC_INDEX=1
PY=/root/autodl-tmp/venv_gte/bin/python
exec 9>08_logs/queue.lock
flock -n 9
trap 'echo ERROR line $LINENO; date' ERR
date
while kill -0 $1 2>/dev/null; do sleep 15; done
test $(grep -c '^DONE ' 08_logs/reader.log) -eq 4
$PY -u reader_metrics.py >08_logs/metrics_full.log
echo 'READER STATS DONE'
while kill -0 $2 2>/dev/null; do sleep 15; done
for tier in orig 1e5 1e6; do
    summary=04_equivalence/${tier}_csr_summary.json
    test -s $summary
    grep -q 'n.: 200,' $summary
    grep -q 'mismatches.: \[\]' $summary
done
date
echo 'ARCHIVE CHECK DONE'
for spec in validation:40 orig_local:200 1e5_local:200 1e6_local:200; do
    RUN_LABEL=isolated_ $PY -u verify.py $spec >>08_logs/paired.log 2>&1
    echo PAIRED_DONE $spec
    date
done
echo 'ISOLATED DONE'
$PY -u formal_run.py >08_logs/formal.log 2>&1
echo 'REPLAY DONE'
date

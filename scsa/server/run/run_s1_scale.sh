#!/usr/bin/env bash
# S1: scale experiment on the REAL WikiKG2 graph (1e5 / 1e6 / 1e7 edges per question).
# Reuses the production chain end to end: expand -> embed missing labels -> scorer -> ranker ->
# hypothesis features -> learned weights -> selection, plus a timed pass for the latency breakdown.
#
# Usage: bash run_s1_scale.sh expand|emb|score|eval <tier>
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$SCSA_CODE"
PY_GTE="${PY_GTE:-/root/autodl-tmp/venv_gte/bin/python}"
step="${1:?step}"; tier="${2:?tier e.g. 1e5}"
case "$tier" in
  1e5) T=100000;  N=400 ;;
  1e6) T=1000000; N=200 ;;
  1e7) T=10000000; N=40 ;;
  *) echo "unknown tier $tier"; exit 1 ;;
esac
PKL="$SCSA_WORK/data/proc/s1_${tier}.pkl"
SC="$R/ext/s1_scores_${tier}.pkl"
RK_="$R/ext/s1_rank_${tier}.pkl"
FE="$R/ext/s1_featsU_${tier}.pkl"

if [[ "$step" == expand ]]; then
  python server/s1/s1_expand.py --kg "$KG" --pkl "$P/test.pkl" --target "$T" --n "$N" --out "$PKL"
fi

if [[ "$step" == emb ]]; then
  # append-only; labels already in the cache (the published candidate graphs come from this KG) are skipped
  "$PY_GTE" embed_cache.py --pkls "$PKL" --out-dir "$E" --model "$SCSA_WORK/models/gte-large-en-v1.5" \
      --backend hf --bs 512
fi

if [[ "$step" == score ]]; then
  python retriever.py infer --pkl "$PKL" --emb-dir "$E" --ckpt "$R/ret_full_gte_s42.pt" --out "$SC"
  python retriever.py infer --pkl "$PKL" --emb-dir "$E" --ckpt "$R/ret_chain_s42.pt" --out "$RK_"
fi

if [[ "$step" == eval ]]; then
  python lhd_build.py --pkl "$PKL" --scores "$SC" --rank-scores "$RK_" --out "$FE" --workers 8
  python lhd_train.py select --feats "$FE" --pkl "$PKL" --scores "$SC" --ckpt "$L/lhdL_s42.pt" \
      --out "$R/ext/s1_sel_lhdL_${tier}.pkl" --metrics "$R/ext/s1_metrics_lhdL_${tier}.json" \
      | grep -E "^K= *(25|50|100) ALL" || true
  python assemble.py --pkl "$PKL" --scores "$SC" --ks 25 50 100 --out "$R/ext/s1_topk_${tier}.json" \
      --strategies topk | grep -E "^topk|K=" || true
  python server/s1/s1_timing.py --pkl "$PKL" --scores "$SC" --rank "$RK_" --ckpt "$L/lhdL_s42.pt" \
      --tier "$T" --out "$R/ext/s1_timing_${tier}.json"
fi
echo "##### S1 $step $tier DONE #####"

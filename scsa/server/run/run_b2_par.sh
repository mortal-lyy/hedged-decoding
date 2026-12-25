#!/usr/bin/env bash
# B2 (parallel driver). Same work as run_b2_gretriever.sh, but the configurations are claimed by
# N workers through an atomic mkdir lock instead of being run one after another. baseline_gretriever.py
# has no internal parallelism (its CPU use is only BLAS threads), so N concurrent runs with a small
# per-run thread cap scale close to linearly on the 25-core quota.
#
# CWQ now uses the full-train scorer from B4 (tag cwqF); the 6-shard scores it used before are
# superseded, and the plan requires every CWQ baseline to read the same scorer the paper reports.
#
# Usage: WORKERS=4 THREADS=3 bash run_b2_par.sh
set -uo pipefail
source "$(dirname "$0")/../env.sh"
cd "$SCSA_CODE"
NW="${WORKERS:-4}"
NT="${THREADS:-3}"
CLAIM="$R/.b2_claims"
mkdir -p "$CLAIM"

export OMP_NUM_THREADS="$NT" MKL_NUM_THREADS="$NT" OPENBLAS_NUM_THREADS="$NT" NUMEXPR_NUM_THREADS="$NT"

# name|pkl|scores|emb-dir|topk|topk_e   -- ordered longest-first so the slow runs start early
CFG=()
for sd in 44 43 42; do
  for knobs in "20 20" "10 10" "3 5" "3 3"; do set -- $knobs
    CFG+=("gtsqa_s$sd|$P/test.pkl|$R/scores_full_gte_test_s$sd.pkl|$E|$1|$2")
  done
done
SC_CWQ="$R/scores_cwqF_test_s42.pkl"; [ -f "$SC_CWQ" ] || SC_CWQ="$R/scores_cwq_test_s42.pkl"
for knobs in "10 10" "3 5"; do set -- $knobs
  CFG+=("webqsp_s42|$P/webqsp_test.pkl|$R/scores_webqsp_test_s42.pkl|$E_BGE|$1|$2")
  CFG+=("cwqF_s42|$P/cwq_test.pkl|$SC_CWQ|$E|$1|$2")
done

worker() {
  local wid="$1" c name pkl sc emb tk te out lg
  for c in "${CFG[@]}"; do
    IFS='|' read -r name pkl sc emb tk te <<< "$c"
    out="$R/sel_gretO_${name}_k${tk}e${te}.pkl"
    lg="$LOGS/b2_gret_${name}_k${tk}e${te}.log"
    [ -f "$out" ] && continue
    mkdir "$CLAIM/${name}_k${tk}e${te}" 2>/dev/null || continue   # atomic claim
    if [ ! -f "$sc" ]; then echo "[w$wid] MISSING SCORES $sc -> skip $name k${tk}e${te}"; continue; fi
    echo "[w$wid] $(date +%H:%M:%S) start $name k${tk}e${te}"
    python baseline_gretriever.py --pkl "$pkl" --emb-dir "$emb" --scores "$sc" --out "$out" \
        --topk "$tk" --topk-e "$te" --cost-e 0.5 > "$lg" 2>&1
    if [ $? -eq 0 ] && [ -f "$out" ]; then
      echo "[w$wid] $(date +%H:%M:%S) DONE $name k${tk}e${te}"
      grep -E "mean selected|PCST failures" "$lg" | sed "s/^/[w$wid] /"
      sed -n '/^== ALL/,/K= 100/p' "$lg" | sed "s/^/[w$wid] /"
    else
      echo "[w$wid] $(date +%H:%M:%S) FAILED $name k${tk}e${te}"; tail -n 5 "$lg" | sed "s/^/[w$wid] /"
      rmdir "$CLAIM/${name}_k${tk}e${te}" 2>/dev/null
    fi
  done
  echo "[w$wid] queue exhausted"
}

echo "##### B2-par start $(date +%H:%M:%S): $NW workers x $NT threads, ${#CFG[@]} configs #####"
for i in $(seq 1 "$NW"); do worker "$i" & sleep 2; done
wait
echo "##### B2-par all workers finished $(date +%H:%M:%S) #####"
ls "$R"/sel_gretO_* | wc -l
# agreement with the local networkx substitute (same prizes, different solver)
python server/tools/compare_sel.py "$R/sel_gretO_gtsqa_s42_k3e3.pkl" gret "$R/sel_gret_nx_s42.pkl" gret 50 || true
echo "##### B2 DONE #####"

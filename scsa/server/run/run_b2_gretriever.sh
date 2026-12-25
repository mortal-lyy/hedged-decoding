#!/usr/bin/env bash
# B2: G-Retriever with the OFFICIAL PCST solver (pcst_fast), replacing the networkx Steiner approximation used locally.
# baseline_gretriever.py copies the prize/cost construction of the official retrieval_via_pcst verbatim.
# Official WebQSP knobs: topk=3, topk_e=5 (src/dataset/webqsp.py); the larger setting is reported as a second row.
# CPU only. Usage: bash run_b2_gretriever.sh
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$SCSA_CODE"
python server/tests/test_pcst.py

run() { # name pkl scores emb topk topk_e
  local out="$R/sel_gretO_$1_k$5e$6.pkl"
  [ -f "$out" ] && { echo "skip $out"; return; }
  python baseline_gretriever.py --pkl "$2" --emb-dir "$4" --scores "$3" --out "$out" --topk "$5" --topk-e "$6" --cost-e 0.5 \
    | tee "$LOGS/b2_gret_$1_k$5e$6.log" | grep -E "mean selected|PCST failures|^== |K=" || true
}
for sd in 42 43 44; do
  for knobs in "3 5" "3 3" "10 10" "20 20"; do set -- $knobs
    run "gtsqa_s$sd" "$P/test.pkl" "$R/scores_full_gte_test_s$sd.pkl" "$E" "$1" "$2"
  done
done
for knobs in "3 5" "10 10"; do set -- $knobs
  run "cwq_s42" "$P/cwq_test.pkl" "$R/scores_cwq_test_s42.pkl" "$E" "$1" "$2"
  run "webqsp_s42" "$P/webqsp_test.pkl" "$R/scores_webqsp_test_s42.pkl" "$E_BGE" "$1" "$2"
done
# agreement with the local networkx substitute (same prizes, different solver)
python server/tools/compare_sel.py "$R/sel_gretO_gtsqa_s42_k3e3.pkl" gret "$R/sel_gret_nx_s42.pkl" gret 50 || true
echo "##### B2 DONE #####"

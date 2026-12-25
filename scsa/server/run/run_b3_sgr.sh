#!/usr/bin/env bash
# B3: OFFICIAL SubgraphRAG retrieval pipeline (their preprocessing, their gte embedding step, their shortest-path
# labels, their training loop and model selection) on CWQ and WebQSP, 3 seeds. Code deviations: server/sgr/patch_official.py.
# Usage: bash run_b3_sgr.sh setup | emb <cwq|webqsp> | train <cwq|webqsp> "<seeds>" | post <cwq|webqsp> "<seeds>"
set -euo pipefail
source "$(dirname "$0")/../env.sh"
G="$REPOS/SubgraphRAG-main/retrieve_srv"
PY_GTE="${PY_GTE:-/root/autodl-tmp/venv_gte/bin/python}"
export GTE_PATH="$SCSA_WORK/models/gte-large-en-v1.5" TQDM_DISABLE=1
step="${1:?step}"; d="${2:-cwq}"
export SGR_RAW_DIR="$SCSA_WORK/data/$d/data"

if [[ "$step" == setup ]]; then
  [ -d "$G" ] || python "$SCSA_CODE/server/sgr/patch_official.py" --src "$REPOS/SubgraphRAG-main/retrieve" --dst "$G"
  python -c "import wandb" 2>/dev/null || pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple wandb
  python -c "import wandb, pydantic, networkx; print('wandb', wandb.__version__)"
fi
if [[ "$step" == emb ]]; then          # official emb.py; gte needs the pinned-transformers venv
  cd "$G"
  [ -f "data_files/$d/emb/gte-large-en-v1.5/test.pth" ] || "$PY_GTE" emb.py -d "$d" 2>&1 | grep -vE "^\s*$" | tee "$LOGS/b3_emb_$d.log" | tail -n 8
  ls -la "data_files/$d/emb/gte-large-en-v1.5/" "data_files/$d/processed/"
fi
if [[ "$step" == train ]]; then        # seeds in parallel: embeddings are memory-mapped and shared
  SEEDS="${3:-42 43 44}"; cd "$G"
  for sd in $SEEDS; do
    ls -d "${d}_s${sd}_"*/cpt.pth >/dev/null 2>&1 && [ -f "$LOGS/b3_train_${d}_s$sd.done" ] && { echo "skip seed $sd"; continue; }
    rm -rf "${d}_s${sd}_"*
    cfg="configs/retriever/${d}_s$sd.yaml"
    sed -e "s/seed: 42/seed: $sd/" -e "s/save_prefix: '$d'/save_prefix: '${d}_s$sd'/" "configs/retriever/$d.yaml" > "$cfg"
    ( SGR_CONFIG="$cfg" python train.py -d "$d" > "$LOGS/b3_train_${d}_s$sd.log" 2>&1 && touch "$LOGS/b3_train_${d}_s$sd.done" ) &
    sleep 5
  done
  wait
  for sd in $SEEDS; do grep -E "EPOCH .* val" "$LOGS/b3_train_${d}_s$sd.log" | sort -t"'" -k3 | tail -n 1; [ -f "$LOGS/b3_train_${d}_s$sd.done" ] || echo "SEED $sd FAILED"; done
fi
if [[ "$step" == post ]]; then         # official inference + official eval + adapter to our selection format + our metrics
  SEEDS="${3:-42 43 44}"
  T="$d"; [ "$d" == cwq ] && T=cwqF   # tag of our own artifacts on this dataset (full-train CWQ scorer)
  for sd in $SEEDS; do
    cd "$G"; ck=$(ls -d "${d}_s${sd}_"*/ | head -n 1)
    [ -f "${ck}retrieval_result.pth" ] || python inference.py -p "${ck}cpt.pth" > "$LOGS/b3_infer_${d}_s$sd.log" 2>&1
    python eval.py -d "$d" -p "${ck}retrieval_result.pth" --k_list 25,50,100,200 2>/dev/null | tee "$LOGS/b3_offeval_${d}_s$sd.log" | tail -n 6
    cd "$SCSA_CODE"
    python server/sgr/adapt_result.py --result "$G/${ck}retrieval_result.pth" --pkl "$P/${d}_test.pkl" \
        --out "$R/sel_sgrO_${d}_s$sd.pkl" --scores-out "$R/scores_sgrO_${d}_test_s$sd.pkl"
    sc="$R/scores_${T}_test_s$sd.pkl"; [ -f "$sc" ] || sc="$R/scores_${T}_test_s42.pkl"
    python server/tools/eval_sel.py --pkl "$P/${d}_test.pkl" --sel "$R/sel_sgrO_${d}_s$sd.pkl" --strategies sgrO --ks 25 50 100 \
        --scores "$sc" --out "$X/b3_eval_sgrO_${d}_s$sd.json" | grep -E "^== ALL|sgrO|__topk|paired" || true
  done
fi
echo "##### B3 step $step $d DONE #####"

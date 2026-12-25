#!/usr/bin/env bash
# B1: OFFICIAL GNN-RAG (ReaRev) on the FULL GTSQA training set (27,677 questions) and the full 1,622-question test set.
# Locally this ran with 1,500 training questions on a 400-question subset because the loader's dense arrays did not fit
# in 31 GB of RAM. Hyper-parameters are the official CWQ ones: --lm sbert (all-MiniLM-L6-v2), entity_dim 50,
# batch 8, num_iter 2, num_ins 3, num_gnn 3. Code deviations: see server/gnnrag/patch_official.py (P1-P4).
# Usage: bash run_b1_gnnrag.sh convert | time | train "<seeds>" <epochs> | post "<seeds>"
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$SCSA_CODE"
D="$SCSA_WORK/data/gnnrag_gtsqa_full"; G="$REPOS/GNN-RAG-main/gnn_srv"; CK="$SCSA_WORK/runs/gnnrag_ckpt"
mkdir -p "$D" "$CK"
COMMON="--entity_dim 50 --batch_size 8 --eval_every 2 --data_folder $D/ --lm sbert --num_iter 2 --num_ins 3 --num_gnn 3 --relation_word_emb True --name gtsqa --data_eff --test_batch_size 8 --checkpoint_dir $CK/"
step="${1:-all}"

if [[ "$step" == convert || "$step" == all ]]; then
  [ -f "$D/train.json" ] || python gnnrag_convert.py --train-pkls $(ls "$S"/train_s*.pkl | sort) --val "$P/val.pkl" --test "$P/test.pkl" \
      --max-train 100000000 --out-dir "$D" 2>&1 | grep -E "questions|entities|Traceback|Error"
  python server/gnnrag/patch_official.py --src "$REPOS/GNN-RAG-main/gnn" --dst "$G"
  wc -l "$D"/train.json "$D"/dev.json "$D"/test.json "$D"/entities.txt "$D"/relations.txt
fi
if [[ "$step" == time ]]; then   # 2 epochs: measures epoch time and peak memory before committing to a full run
  cd "$G"; /usr/bin/time -v python main.py ReaRev $COMMON --num_epoch 2 --experiment_name rearev_timing --seed 42 2>&1 \
     | grep -E "Epoch:|EVAL|TEST|Maximum resident|Elapsed|Traceback|Error|cases in total|max local|max_facts" | tee "$LOGS/b1_timing.log"
fi
if [[ "$step" == train ]]; then
  SEEDS="${2:-42 43 44}"; EP="${3:?epochs}"
  cd "$G"
  for sd in $SEEDS; do
    n="rearev_gtsqa_s$sd"
    [ -f "$CK/$n-final.ckpt" ] || python main.py ReaRev $COMMON --num_epoch "$EP" --experiment_name "$n" --seed "$sd" > "$LOGS/b1_train_s$sd.log" 2>&1
    grep -E "BEST EVAL|Final evaluation|TEST F1" "$LOGS/b1_train_s$sd.log" | tail -n 6
    python main.py ReaRev $COMMON --num_epoch "$EP" --experiment_name "$n" --seed "$sd" --is_eval --load_experiment "$n-h1.ckpt" > "$LOGS/b1_eval_s$sd.log" 2>&1
    grep -E "avg_hits|avg_f1|TEST F1" "$LOGS/b1_eval_s$sd.log" | tail -n 3
    cp "$CK/${n}_test.info" "$CK/${n}_test_h1.info"
  done
fi
if [[ "$step" == post ]]; then
  SEEDS="${2:-42 43 44}"
  for sd in $SEEDS; do
    for m in 5 10; do
      python gnnrag_postprocess.py --info "$CK/rearev_gtsqa_s${sd}_test_h1.info" --test-json "$D/test.json" --pkl "$P/test.pkl" \
        --scores "$R/scores_full_gte_test_s$sd.pkl" --out "$R/sel_gnnragO_full_s${sd}_m$m.pkl" --top-m "$m" | tee "$LOGS/b1_post_s${sd}_m$m.log" | grep -E "hit@|^== ALL|^== unseen|K=  50" || true
    done
  done
fi
echo "##### B1 step $step DONE #####"

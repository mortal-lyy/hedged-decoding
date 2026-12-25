#!/usr/bin/env bash
# B4: CWQ with the FULL training set (18 shards, 27,639 questions) instead of the 6 shards (9,216) used locally.
# Faithful port of the local chain: run_item5.ps1 (scorer) -> run_c.ps1 (chains, ranker) -> run_c3.ps1 (featsU)
# -> run_c3b.ps1 (label-objective weight network, variant L) + recall objective (variant U).
# All outputs carry the tag "cwqF" so nothing produced locally (tag "cwq") is overwritten.
# Usage: bash run_b4_cwq_full.sh "42 43 44"
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$SCSA_CODE"
SEEDS="${1:-42 43 44}"
NSH=18
W="${WORKERS:-16}"
shards() { for i in $(seq 0 $((NSH-1))); do printf "%s/cwq_train_s%02d.pkl\n" "$S" "$i"; done; }
TRAIN=$(shards | paste -sd, -)
mkdir -p "$R/hn" "$RK" "$L" "$R/chains"

echo "##### [B4] gte embeddings for the 12 new shards (extends the cache in place, append-only) #####"
# The gte remote code breaks under transformers 5.x (index error in the embedding layer). PY_GTE is a venv pinned to the
# local versions (transformers 4.46.3); its output matches the cached embeddings (cosine 1.0000 on 2000 labels).
PY_GTE="${PY_GTE:-/root/autodl-tmp/venv_gte/bin/python}"
for i in $(seq 6 $((NSH-1))); do
  sh=$(printf "%s/cwq_train_s%02d.pkl" "$S" "$i"); lg=$(printf "%s/b4_embed_s%02d.log" "$LOGS" "$i")
  "$PY_GTE" embed_cache.py --pkls "$sh" --out-dir "$E" --model "$SCSA_WORK/models/gte-large-en-v1.5" --backend hf --bs 512 > "$lg" 2>&1 \
    || { echo "EMBED FAILED on $sh, see $lg"; tail -n 5 "$lg"; exit 1; }
  grep -E "^done" "$lg" || { echo "EMBED produced no 'done' line for $sh"; exit 1; }
done
# every label of every training shard must now be in the cache (missing labels would silently become zero vectors)
python - <<EOF
import json, pickle, glob, sys
known = set(json.load(open("$E/labels.json", encoding="utf-8"))); kq = set(json.load(open("$E/questions.json", encoding="utf-8")))
miss = mq = 0
for p in sorted(glob.glob("$S/cwq_train_s*.pkl")):
    for r in pickle.load(open(p, "rb")):
        miss += sum(1 for s in r["ent_labels"] if s not in known) + sum(1 for s in r["rel_labels"] if s not in known); mq += r["question"] not in kq
print("embedding cache coverage check: missing labels", miss, "missing questions", mq)
sys.exit(1 if (miss or mq) else 0)
EOF

for sd in $SEEDS; do
  echo "##### [B4] seed $sd: scorer on 18 shards #####"
  [ -f "$R/ret_cwqF_s$sd.pt" ] || python retriever.py train --train "$TRAIN" --val "$P/cwq_val.pkl" --emb-dir "$E" \
      --out "$R/ret_cwqF_s$sd.pt" --labels gold --seed "$sd" --epochs 8 --patience 3
  for sp in cwq_test cwq_val; do
    [ -f "$R/scores_${sp/cwq/cwqF}_s$sd.pkl" ] || python retriever.py infer --pkl "$P/$sp.pkl" --emb-dir "$E" \
        --ckpt "$R/ret_cwqF_s$sd.pt" --out "$R/scores_${sp/cwq/cwqF}_s$sd.pkl"
  done

  echo "##### [B4] seed $sd: shard scores + chains #####"
  mkdir -p "$R/chains/cwqF_s$sd"
  for i in $(seq 0 $((NSH-1))); do
    sh=$(printf "%s/cwq_train_s%02d.pkl" "$S" "$i"); sc=$(printf "%s/hn/scores_cwqF_train_s%02d_s%s.pkl" "$R" "$i" "$sd")
    o=$(printf "%s/chains/cwqF_s%s/chains_cwq_train_s%02d.pkl" "$R" "$sd" "$i")
    [ -f "$sc" ] || python retriever.py infer --pkl "$sh" --emb-dir "$E" --ckpt "$R/ret_cwqF_s$sd.pt" --out "$sc"
    [ -f "$o" ]  || python pathtrain_chains.py --pkl "$sh" --scores "$sc" --out "$o" --workers "$W"
  done

  echo "##### [B4] seed $sd: ranker (1 epoch, lambda 0.01, listwise) #####"
  [ -f "$R/ret_chain_cwqF_s$sd.pt" ] || python retriever.py train --train "$TRAIN" --val "$P/cwq_val.pkl" --emb-dir "$E" \
      --out "$R/ret_chain_cwqF_s$sd.pt" --labels gold --seed "$sd" --epochs 1 --patience 1 --lr 1e-4 \
      --init "$R/ret_cwqF_s$sd.pt" --chain-dir "$R/chains/cwqF_s$sd" --chain-weight 0.01 --chain-loss listwise --val-metric star50
  for sp in cwq_test cwq_val; do
    [ -f "$RK/rank_${sp/cwq/cwqF}_s$sd.pkl" ] || python retriever.py infer --pkl "$P/$sp.pkl" --emb-dir "$E" \
        --ckpt "$R/ret_chain_cwqF_s$sd.pt" --out "$RK/rank_${sp/cwq/cwqF}_s$sd.pkl"
  done

  echo "##### [B4] seed $sd: featsU (base top-20 U ranker top-20) #####"
  FEATS=""
  for i in $(seq 0 $((NSH-1))); do
    sh=$(printf "%s/cwq_train_s%02d.pkl" "$S" "$i"); sc=$(printf "%s/hn/scores_cwqF_train_s%02d_s%s.pkl" "$R" "$i" "$sd")
    rs=$(printf "%s/rank_cwqF_train_s%02d_s%s.pkl" "$RK" "$i" "$sd"); o=$(printf "%s/featsU_cwqF_train_s%02d_s%s.pkl" "$L" "$i" "$sd")
    [ -f "$rs" ] || python retriever.py infer --pkl "$sh" --emb-dir "$E" --ckpt "$R/ret_chain_cwqF_s$sd.pt" --out "$rs"
    [ -f "$o" ]  || python lhd_build.py --pkl "$sh" --scores "$sc" --rank-scores "$rs" --out "$o" --workers "$W"
    FEATS="${FEATS:+$FEATS,}$o"
  done
  for sp in cwq_val cwq_test; do
    t=${sp/cwq/cwqF}
    [ -f "$L/featsU_${t}_s$sd.pkl" ] || python lhd_build.py --pkl "$P/$sp.pkl" --scores "$R/scores_${t}_s$sd.pkl" \
        --rank-scores "$RK/rank_${t}_s$sd.pkl" --out "$L/featsU_${t}_s$sd.pkl" --workers "$W"
  done

  echo "##### [B4] seed $sd: weight networks L (label) and U (recall), selections, top-k #####"
  for v in L U; do
    obj=label; [ "$v" = U ] && obj=recall
    [ -f "$L/lhd${v}_cwqF_s$sd.pt" ] || python lhd_train.py train --feats "$FEATS" --val-feats "$L/featsU_cwqF_val_s$sd.pkl" \
        --val-pkl "$P/cwq_val.pkl" --val-scores "$R/scores_cwqF_val_s$sd.pkl" --out "$L/lhd${v}_cwqF_s$sd.pt" \
        --epochs 6 --eps 0.01 --objective "$obj"
    python lhd_train.py select --feats "$L/featsU_cwqF_test_s$sd.pkl" --pkl "$P/cwq_test.pkl" \
        --scores "$R/scores_cwqF_test_s$sd.pkl" --ckpt "$L/lhd${v}_cwqF_s$sd.pt" --out "$L/sel_lhd${v}_cwqF_s$sd.pkl" \
        --metrics "$L/metrics_lhd${v}_cwqF_s$sd.json" | grep -E "^K= *(25|50|100) ALL" || true
  done
  python assemble.py --pkl "$P/cwq_test.pkl" --scores "$R/scores_cwqF_test_s$sd.pkl" --ks 25 50 100 \
      --out "$R/cwqF_topk_s$sd.json" --save-sel "$R/sel_cwqF_topk_s$sd.pkl" --strategies topk | grep -E "^== |^topk|K=" || true
done
echo "##### B4 DONE #####"
# Readers (need DEEPSEEK_API_KEY; can also be run from the local machine after copying the sel files back):
#   python reader.py --pkl $P/cwq_test.pkl --sel $L/sel_lhdL_cwqF_s42.pkl --strategy lhd  --k 50 --out $R/reader_cwqF_lhdL_50_s42.json --workers 6
#   python reader.py --pkl $P/cwq_test.pkl --sel $R/sel_cwqF_topk_s42.pkl --strategy topk --k 50 --out $R/reader_cwqF_topk_50_s42.json --workers 6

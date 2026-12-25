#!/usr/bin/env bash
# Source this file in every shell on the server:   source /data/scsa/server/env.sh
# Edit the two roots below if the data disk is mounted elsewhere.
export SCSA_WORK="${SCSA_WORK:-/data/scsa_work}"     # mirror of D:\scsa_work
export SCSA_CODE="${SCSA_CODE:-/data/scsa}"          # mirror of C:\Users\user\scsa

# Path translation for the Windows-authored scripts (see scsa_paths.py).
export PYTHONPATH="$SCSA_CODE/server/sitecustomize:$SCSA_CODE:${PYTHONPATH:-}"
export PYTHONUTF8=1
export KMP_DUPLICATE_LIB_OK=TRUE
export TOKENIZERS_PARALLELISM=false

# Hugging Face: mainland mirror; caches on the data disk.
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="$SCSA_WORK/hf_cache"
export WANDB_MODE=offline

# Convenience variables used by the run scripts.
export P="$SCSA_WORK/data/proc"
export S="$P/shards"
export E="$SCSA_WORK/data/emb_gte"      # gte-large cache (GTSQA, CWQ)
export E_BGE="$SCSA_WORK/data/emb"      # bge-large cache (WebQSP scorer)
export R="$SCSA_WORK/runs"
export L="$R/lhd"
export RK="$R/rank"
export X="$R/ext"
export REPOS="$SCSA_WORK/repos"
export KG="$SCSA_WORK/data/ogbl_wikikg2" # processed WikiKG2 (edge_ids.npy ...), built by server/kg/build_wikikg2.py
export LOGS="$SCSA_WORK/server_logs"
mkdir -p "$LOGS" "$HF_HOME"

# Reader API key is NOT stored here. Before reader runs:  export DEEPSEEK_API_KEY=...

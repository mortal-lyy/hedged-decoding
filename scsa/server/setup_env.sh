#!/usr/bin/env bash
# One-time environment setup on the server (Ubuntu 22.04, CUDA 12.x driver, conda available).
# Creates separate environments because the official baselines pin incompatible versions.
#   scsa      : our pipeline + G-Retriever PCST + analysis          (python 3.11, torch 2.5 cu121)
#   gnnrag    : official GNN-RAG ReaRev                              (python 3.9,  torch per its requirements.txt)
#   sgrag     : official SubgraphRAG retriever + RAPL (same stack)   (python 3.10, torch 2.1 cu121, PyG 2.5.3)
#   llmft     : GCR / RoG fine-tuning and constrained decoding       (python 3.12 via poetry for GCR; 3.10 for RoG)
# Run section by section; each block is independent. Nothing here downloads model weights (see fetch_weights.sh).
set -euo pipefail
source "$(dirname "$0")/env.sh"
PIPI="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

sec() { echo; echo "================ $* ================"; }

if [[ "${1:-all}" == "all" || "$1" == "scsa" ]]; then
  sec "env: scsa"
  conda create -y -n scsa python=3.11
  conda run -n scsa pip install -i "$PIPI" torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
  conda run -n scsa pip install -i "$PIPI" torch_geometric==2.6.1 numpy scipy pandas pyarrow networkx tqdm psutil \
      openai transformers sentence-transformers datasets huggingface_hub scikit-learn pcst_fast
  # sanity: the official PCST solver must return a non-degenerate tree (it did not on the Windows machine)
  conda run -n scsa python "$SCSA_CODE/server/tests/test_pcst.py"
fi

if [[ "${1:-all}" == "all" || "$1" == "gnnrag" ]]; then
  sec "env: gnnrag (official requirements.txt)"
  conda create -y -n gnnrag python=3.9
  conda run -n gnnrag pip install -i "$PIPI" -r "$REPOS/GNN-RAG-main/gnn/requirements.txt"
fi

if [[ "${1:-all}" == "all" || "$1" == "sgrag" ]]; then
  sec "env: sgrag (SubgraphRAG retrieve/requirements + RAPL)"
  conda create -y -n sgrag python=3.10
  conda run -n sgrag pip install -i "$PIPI" -r "$REPOS/SubgraphRAG-main/retrieve/requirements/retriever.txt"
  conda run -n sgrag pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
  conda run -n sgrag pip install -i "$PIPI" torch_geometric==2.5.3
  conda run -n sgrag pip install pyg_lib==0.3.1 torch_scatter==2.1.2 torch_sparse==0.6.18 -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
  conda run -n sgrag pip install -i "$PIPI" termcolor openai==0.28 wandb datasets transformers
fi

if [[ "${1:-all}" == "all" || "$1" == "llmft" ]]; then
  sec "env: llmft (GCR via poetry, python 3.12)"
  conda create -y -n llmft python=3.12
  conda run -n llmft pip install -i "$PIPI" poetry
  ( cd "$REPOS/synth-kgqa-main/benchmarks/graph-constrained-reasoning" && conda run -n llmft poetry install )
  conda run -n llmft pip install flash-attn --no-build-isolation
  sec "env: rog (python 3.10)"
  conda create -y -n rog python=3.10
  conda run -n rog pip install -i "$PIPI" -r "$REPOS/synth-kgqa-main/benchmarks/reasoning-on-graphs/requirements.txt"
fi

if [[ "${1:-all}" == "all" || "$1" == "synth" ]]; then
  sec "env: synth (GTSQA authors' framework: compute_neighs_and_sp.py needs dgl)"
  conda create -y -n synth python=3.10
  ( cd "$REPOS/synth-kgqa-main" && conda run -n synth pip install -i "$PIPI" -e . )
  conda run -n synth pip install -U dgl -f https://data.dgl.ai/wheels/torch-2.4/repo.html
  ( cd "$REPOS/synth-kgqa-main/benchmarks/llm_graph_walk" && conda run -n synth pip install -i "$PIPI" -e . )
fi
echo "setup done"

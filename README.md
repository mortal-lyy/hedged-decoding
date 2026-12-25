# Hedged Decoding: Budgeted Evidence Selection for Knowledge Graph Question Answering

This repository contains the code for the paper *Hedged Decoding: Budgeted Evidence Selection for Knowledge Graph Question Answering*. Given a question, its linked entities (the seeds) and a candidate graph, hedged decoding chooses at most `K` triples and passes them to a frozen language-model reader.

## Contributions

Hedged decoding treats evidence selection under a triple budget as weighted coverage over structure and answer hypotheses. A hypothesis pairs a depth bound for each seed with a candidate answer and the paths that connect the answer to the seeds, and the selector maximizes the weighted fraction of each hypothesis's evidence that is retained. This objective is additive over triples, so ranking the accumulated contribution of each triple solves it exactly, and pruning hypotheses costs at most the discarded weight. The decoder separates triple scoring from the ranking of candidate answers and supports two weightings: Fixed derives hypothesis weights from path costs and a depth prior and needs no model beyond the triple scorer, and Learned adds a path ranker and a set-based weighting network. In both variants the allocation step is a grouped aggregation over hypothesis–triple pairs followed by a top-`K` query. On GTSQA with a budget of 50 triples, mean evidence recall rises from 0.667 for independent Top-K ranking to 0.862 with Fixed and 0.892 with Learned, and the answer hit rate of a Qwen2.5-7B-Instruct reader rises from 0.549 to 0.716 and 0.771. Learned exceeds G-Retriever, GNN-RAG and SubgraphRAG under the same budget, and on ComplexWebQuestions it recovers 0.750 of the reference triples, where RAPL and GCR recover 0.308 and 0.358. Controlled comparisons across budgets, question structures, weighting variants and graph sizes show that retaining several candidate answers contributes more than varying the depth bounds and that the choice of retained hypotheses matters more than their weights. On million-edge neighborhoods that a retrieval service builds at request time from WikiKG2, Fixed recovers 0.735 of the reference evidence with 50 triples, compared with 0.713 for Learned and 0.638 for Top-K, which gives guidance on the variant to deploy for a given reader budget and neighborhood size.

## Repository layout

| Path | Content |
|---|---|
| `scsa/` | Core implementation and the experiment scripts for GTSQA, ComplexWebQuestions (CWQ) and WebQuestionsSP (WebQSP) |
| `scsa/server/` | Linux environment setup, official-baseline adapters (GNN-RAG, G-Retriever, SubgraphRAG), WikiKG2 preprocessing and neighborhood expansion |
| `v7_runs/` | Scale experiments on 10^5- and 10^6-edge neighborhoods and the CWQ reader runs with Qwen2.5-7B-Instruct; `REPRODUCE_zh.md` lists the commands |
| `v9_experiments/` | Optimized decoder (`fast_decode.py`, `csr_search.py`), equivalence checks, the online retrieval service and its replay |

The three folders are siblings on purpose: `v9_experiments` imports from `../scsa` unless `SCSA_CODE` is set.

Main modules in `scsa/`:

| File | Role |
|---|---|
| `prep_gtsqa.py`, `prep_webqsp.py` | Convert the datasets into per-question records |
| `embed_cache.py` | Text-embedding cache for entity labels, relation labels and questions |
| `retriever.py` | Triple scorer (training and inference) |
| `assemble.py` | Path search, selection strategies, top-`K` fill and retrieval metrics |
| `lhd_oracle.py`, `lhd_build.py` | Structures, hypothesis construction and hypothesis features |
| `pathtrain_chains.py` | Reference and competing paths for training the path ranker |
| `lhd_train.py` | Weighting network, hypothesis weights of both variants and the coverage selection |
| `reader.py`, `std_metrics.py` | Reader prompts and answer metrics |
| `baseline_gretriever.py`, `gnnrag_baseline.py`, `llm_rerank_baseline.py` | Baselines |
| `z13_ci.py`, `significance.py` | Paired bootstrap and multiple-comparison correction |
| `run_*.ps1`, `z*.ps1`, `server/run/*.sh` | End-to-end pipelines for Windows and Linux |

Names in the code and in the paper:

| Paper | Code |
|---|---|
| Top-K | `topk` |
| Fixed | `fixed_order` in `lhd_train.py`, configuration files `fixed_cfg*_s<seed>.json` |
| Learned | checkpoints and selections tagged `lhdL` |

## Setup

`scsa/server/setup_env.sh` creates the conda environments (the `scsa` environment uses Python 3.11 and PyTorch 2.5.1). The scripts read data and write results under one working directory. On Windows the scripts use `D:\scsa_work` and `C:\Users\user\scsa`; on Linux set

```bash
export SCSA_WORK=/path/to/scsa_work
export SCSA_CODE=/path/to/hedged-decoding/scsa
source $SCSA_CODE/server/env.sh
```

and `scsa_paths.py` maps the Windows paths in the scripts to these roots. `python scsa/scsa_paths.py` runs its self-test.

Datasets, embedding models, the reader weights and trained checkpoints are not part of this repository. The pipelines expect GTSQA, CWQ, WebQSP and ogbl-wikikg2 under `$SCSA_WORK/data`, and `v7_runs/fetch.py` downloads Qwen2.5-7B-Instruct and verifies every file against `model_manifest.json`.

## Credentials

No key or password is stored in this repository. Scripts that call the DeepSeek API read `DEEPSEEK_API_KEY` from the environment and stop when it is missing; the Windows scripts that start a local llama.cpp server read `LLAMA_CPP_DIR` and `QWEN_GGUF`. `.env.example` lists all variables.

## Running

```bash
# GTSQA pipeline: embeddings, triple scorer, decoding, evaluation (Windows)
powershell -File scsa/run_pipeline.ps1

# CWQ with the full training set (Linux)
bash scsa/server/run/run_b4_cwq_full.sh "42 43 44"

# Scale experiments on WikiKG2 neighborhoods (Linux)
bash scsa/server/run/run_s1_scale.sh
```

`v7_runs/REPRODUCE_zh.md` gives the commands for the scale and CWQ reader runs, and `v9_experiments/queue_v9.sh` gives the order of the equivalence checks and the online replay.

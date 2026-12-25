# E7 (substitutes): G-Retriever official prize logic + networkx Steiner solver on GTSQA and CWQ; official GNN-RAG ReaRev
# retried at minimal scale (train 300, val 200, test subset 400, batch 4) and compared with our reimplementation on the same subset.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$env:HF_HUB_OFFLINE = "1"; $env:PYTHONUTF8 = "1"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $E = "D:\scsa_work\data\emb_gte"; $D = "D:\scsa_work\data\gnnrag_gtsqa_small"
Set-Location "C:\Users\user\scsa"
"##### [E7a] G-Retriever (official prizes, Steiner-approx solver) GTSQA #####"
& $py baseline_gretriever_nx.py --pkl "$P\test.pkl" --emb-dir $E --scores "$R\scores_full_gte_test_s42.pkl" --out "$R\sel_gret_nx_s42.pkl" --topk 3 --topk-e 3 --cost-e 0.5 | Select-String "mean selected|^== |K="
"--- G-Retriever larger prizes (topk 10, topk_e 10)"
& $py baseline_gretriever_nx.py --pkl "$P\test.pkl" --emb-dir $E --scores "$R\scores_full_gte_test_s42.pkl" --out "$R\sel_gret_nx10_s42.pkl" --topk 10 --topk-e 10 --cost-e 0.5 | Select-String "mean selected|^== |K="
"##### [E7b] G-Retriever on CWQ #####"
& $py baseline_gretriever_nx.py --pkl "$P\cwq_test.pkl" --emb-dir $E --scores "$R\scores_cwq_test_s42.pkl" --out "$R\sel_gret_nx_cwq_s42.pkl" --topk 3 --topk-e 3 --cost-e 0.5 | Select-String "mean selected|^== |K="
"##### [E7c] official GNN-RAG ReaRev, minimal scale #####"
& $py -c "import pickle; t=pickle.load(open(r'$P\test.pkl','rb'))[:400]; pickle.dump(t, open(r'$P\test_sub400.pkl','wb'), protocol=4); v=pickle.load(open(r'$P\val.pkl','rb'))[:200]; pickle.dump(v, open(r'$P\val_sub200.pkl','wb'), protocol=4); print('subsets written')"
& $py gnnrag_convert.py --train-pkls "$P\shards\train_s00.pkl" --val "$P\val_sub200.pkl" --test "$P\test_sub400.pkl" --max-train 300 --out-dir $D | Select-String "wrote|Entity|entities|relations|Traceback"
Set-Location "D:\scsa_work\repos\GNN-RAG-main\gnn_gtsqa"
New-Item -ItemType Directory -Force "checkpoint\pretrain" | Out-Null
& $py main.py ReaRev --entity_dim 50 --num_epoch 20 --batch_size 4 --eval_every 2 --data_folder "$D\" --lm sbert --num_iter 2 --num_ins 3 --num_gnn 3 --relation_word_emb True --name gtsqa_small --experiment_name rearev_small --data_eff --test_batch_size 4 2>&1 | Select-String "Epoch|h1|f1|avg_|Error|Traceback|error|Entity:"
$ck = (Get-ChildItem checkpoint\pretrain -Filter "rearev_small*.ckpt" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1)
if ($ck) {
  "using checkpoint $($ck.Name)"
  & $py main.py ReaRev --entity_dim 50 --num_epoch 20 --batch_size 4 --eval_every 2 --data_folder "$D\" --lm sbert --num_iter 2 --num_ins 3 --num_gnn 3 --relation_word_emb True --name gtsqa_small --experiment_name rearev_small --data_eff --test_batch_size 4 --is_eval --load_experiment $ck.Name 2>&1 | Select-String "avg_|Error|Traceback|error"
}
Get-ChildItem checkpoint\pretrain -Filter "rearev_small*.info" -ErrorAction SilentlyContinue | ForEach-Object { "$($_.Name) $($_.Length)" }
Set-Location "C:\Users\user\scsa"
$info = "D:\scsa_work\repos\GNN-RAG-main\gnn_gtsqa\checkpoint\pretrain\rearev_small_test.info"
if (Test-Path $info) {
  "--- official ReaRev retrieval on test subset (400)"
  & $py gnnrag_postprocess.py --info $info --test-json "$D\test.json" --pkl "$P\test_sub400.pkl" --scores "$R\scores_full_gte_test_s42.pkl" --out "$R\sel_gnnrag_official_sub400.pkl" --top-m 5
  "--- our reimplementation on the same subset"
  & $py gnnrag_baseline.py infer --pkl "$P\test_sub400.pkl" --emb-dir $E --ckpt "$R\gnn8_gte.pt" --scores "$R\scores_full_gte_test_s42.pkl" --ks 25 50 100 --top-m 5 --out "$R\sel_gnnrag_reimpl_sub400.pkl" | Select-String "hit@|^== |K="
} else { "official ReaRev produced no .info (killed or failed) - substitute remains the faithful reimplementation" }
"##### E7 DONE #####"

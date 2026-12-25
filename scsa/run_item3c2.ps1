# Item 3c (retry): official GNN-RAG ReaRev with UTF-8 forced for file IO.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$env:HF_HUB_OFFLINE = "1"; $env:PYTHONUTF8 = "1"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $D = "D:\scsa_work\data\gnnrag_gtsqa"
Set-Location "C:\Users\user\scsa"
"##### [3c-1] re-convert with integer ids (train subset 1000) #####"
& $py gnnrag_convert.py --train-pkls "$P\shards\train_s00.pkl" --val "$P\val.pkl" --test "$P\test.pkl" --max-train 1000 --out-dir $D
Set-Location "D:\scsa_work\repos\GNN-RAG-main\gnn_gtsqa"
New-Item -ItemType Directory -Force "checkpoint\pretrain" | Out-Null
"##### [3c-3] train ReaRev #####"
& $py main.py ReaRev --entity_dim 50 --num_epoch 30 --batch_size 8 --eval_every 2 --data_folder "$D\" --lm sbert --num_iter 2 --num_ins 3 --num_gnn 3 --relation_word_emb True --name gtsqa --experiment_name rearev_gtsqa --data_eff --test_batch_size 8 2>&1 | Select-String "Epoch|h1|f1|avg_|Error|Traceback|error|cases|Entity:"
"##### [3c-4] evaluate on test #####"
Get-ChildItem checkpoint\pretrain | ForEach-Object { "$($_.Name) $($_.Length)" }
$ck = (Get-ChildItem checkpoint\pretrain -Filter "*.ckpt" | Sort-Object LastWriteTime -Descending | Select-Object -First 1)
if ($ck) {
  "using checkpoint $($ck.Name)"
  & $py main.py ReaRev --entity_dim 50 --num_epoch 30 --batch_size 8 --eval_every 2 --data_folder "$D\" --lm sbert --num_iter 2 --num_ins 3 --num_gnn 3 --relation_word_emb True --name gtsqa --experiment_name rearev_gtsqa --data_eff --test_batch_size 8 --is_eval --load_experiment $ck.Name 2>&1 | Select-String "avg_|Error|Traceback|error"
}
Get-ChildItem checkpoint\pretrain -Filter "*.info" | ForEach-Object { "$($_.Name) $($_.Length)" }
Set-Location "C:\Users\user\scsa"
"##### [3c-5] postprocess #####"
& $py gnnrag_postprocess.py --info "D:\scsa_work\repos\GNN-RAG-main\gnn_gtsqa\checkpoint\pretrain\rearev_gtsqa_test.info" --test-json "$D\test.json" --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s42.pkl" --out "$R\sel_gnnrag_official_m5.pkl" --top-m 5
"##### ITEM 3C DONE #####"

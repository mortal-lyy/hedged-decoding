# E7d: official GNN-RAG ReaRev with a larger training subset (1500) on the 400-question test subset, then E8.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$env:HF_HUB_OFFLINE = "1"; $env:PYTHONUTF8 = "1"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $E = "D:\scsa_work\data\emb_gte"; $D = "D:\scsa_work\data\gnnrag_gtsqa_1500"
Set-Location "C:\Users\user\scsa"
"##### [E7d] official ReaRev, train 1500 #####"
& $py gnnrag_convert.py --train-pkls "$P\shards\train_s00.pkl" "$P\shards\train_s01.pkl" --val "$P\val_sub200.pkl" --test "$P\test_sub400.pkl" --max-train 1500 --out-dir $D | Select-String "questions|entities|Traceback"
Set-Location "D:\scsa_work\repos\GNN-RAG-main\gnn_gtsqa"
& $py main.py ReaRev --entity_dim 50 --num_epoch 20 --batch_size 4 --eval_every 2 --data_folder "$D\" --lm sbert --num_iter 2 --num_ins 3 --num_gnn 3 --relation_word_emb True --name gtsqa_1500 --experiment_name rearev_1500 --data_eff --test_batch_size 4 2>&1 | Select-String "Epoch:|EVAL F1|TEST F1|Traceback|Error"
$ck = (Get-ChildItem checkpoint\pretrain -Filter "rearev_1500-h1.ckpt" -ErrorAction SilentlyContinue | Select-Object -First 1)
if ($ck) {
  & $py main.py ReaRev --entity_dim 50 --num_epoch 20 --batch_size 4 --eval_every 2 --data_folder "$D\" --lm sbert --num_iter 2 --num_ins 3 --num_gnn 3 --relation_word_emb True --name gtsqa_1500 --experiment_name rearev_1500 --data_eff --test_batch_size 4 --is_eval --load_experiment $ck.Name 2>&1 | Select-String "avg_hits|avg_f1|Traceback"
}
Set-Location "C:\Users\user\scsa"
$info = "D:\scsa_work\repos\GNN-RAG-main\gnn_gtsqa\checkpoint\pretrain\rearev_1500_test.info"
if (Test-Path $info) { & $py gnnrag_postprocess.py --info $info --test-json "$D\test.json" --pkl "$P\test_sub400.pkl" --scores "$R\scores_full_gte_test_s42.pkl" --out "$R\sel_gnnrag_official1500_sub400.pkl" --top-m 5 | Select-String "hit@|K=  50|K= 100" } else { "no .info for rearev_1500" }
"##### E7d DONE #####"
powershell -NoProfile -ExecutionPolicy Bypass -File ".\run_e8.ps1"

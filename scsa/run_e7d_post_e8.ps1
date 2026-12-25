# Resume after interruption on 2026-10-31: regenerate the partial E7d test.info with the saved rearev_1500-h1 checkpoint,
# run the E7d postprocess, then run E8 (run_e8.ps1).
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$env:HF_HUB_OFFLINE = "1"; $env:PYTHONUTF8 = "1"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $D = "D:\scsa_work\data\gnnrag_gtsqa_1500"
"##### [E7d-resume] official ReaRev eval with rearev_1500-h1.ckpt (regenerate test.info) #####"
Set-Location "D:\scsa_work\repos\GNN-RAG-main\gnn_gtsqa"
& $py main.py ReaRev --entity_dim 50 --num_epoch 20 --batch_size 4 --eval_every 2 --data_folder "$D\" --lm sbert --num_iter 2 --num_ins 3 --num_gnn 3 --relation_word_emb True --name gtsqa_1500 --experiment_name rearev_1500 --data_eff --test_batch_size 4 --is_eval --load_experiment "rearev_1500-h1.ckpt" 2>&1 | Select-String "avg_hits|avg_f1|TEST F1|Traceback|Error"
Set-Location "C:\Users\user\scsa"
$info = "D:\scsa_work\repos\GNN-RAG-main\gnn_gtsqa\checkpoint\pretrain\rearev_1500_test.info"
$n = (Get-Content $info | Measure-Object -Line).Lines
"test.info lines: $n"
if ($n -eq 400) {
  "--- official ReaRev (train 1500) retrieval on test subset (400)"
  & $py gnnrag_postprocess.py --info $info --test-json "$D\test.json" --pkl "$P\test_sub400.pkl" --scores "$R\scores_full_gte_test_s42.pkl" --out "$R\sel_gnnrag_official1500_sub400.pkl" --top-m 5
} else { "test.info incomplete ($n/400) - skipping postprocess" }
"##### E7d DONE #####"
powershell -NoProfile -ExecutionPolicy Bypass -File ".\run_e8.ps1"

# E12b: chain-listwise fine-tune, lambda=0.01, decoder-faithful (unnormalised) path cost. Inference + decoders at the end.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"; $C = "$R\chains"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
$train = (((0..2) + (5..21)) | ForEach-Object { "$S\train_s{0:D2}.pkl" -f $_ }) -join ","
"##### [E12b] chain-listwise fine-tune (lambda=0.01, sum cost), init seed-42 scorer, select on hard-val Star@50 #####"
if (-not (Test-Path "$R\ret_chain_s42.pt")) { & $py retriever.py train --train $train --val "$P\hardval.pkl" --emb-dir $E --out "$R\ret_chain_s42.pt" --labels gold --seed 42 --epochs 4 --patience 4 --lr 1e-4 --init "$R\ret_full_gte_s42.pt" --chain-dir $C --chain-weight 0.01 --chain-loss listwise --val-metric star50 }
foreach ($sp in @("test", "val", "hardval")) {
  if (-not (Test-Path "$R\scores_chain_${sp}_s42.pkl")) { & $py retriever.py infer --pkl "$P\$sp.pkl" --emb-dir $E --ckpt "$R\ret_chain_s42.pt" --out "$R\scores_chain_${sp}_s42.pkl" | Select-String "saved" }
}
"=== decoders on chain scores (cfg2_val) ==="
& $py final_eval.py --pkl "$P\test.pkl" --scores "$R\scores_chain_test_s42.pkl" --cfg cfg2_val.json --out-prefix "$R\final_chain_s42" | Select-String "^K="
"##### E12b DONE #####"

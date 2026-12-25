# E12d: chain-listwise fine-tune with small weight (lambda=1e-3) and per-edge normalised cost, 3 epochs; inference; decoders;
# then (after E12c) diagnostics for base / ctrl2 / chain (lambda 0.01, 1 epoch) / chainL.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"; $C = "$R\chains"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
$train = (((0..2) + (5..21)) | ForEach-Object { "$S\train_s{0:D2}.pkl" -f $_ }) -join ","
"##### [E12d] chain-listwise fine-tune (lambda=1e-3, per-edge normalised cost, 3 epochs) #####"
if (-not (Test-Path "$R\ret_chainL_s42.pt")) { & $py retriever.py train --train $train --val "$P\hardval.pkl" --emb-dir $E --out "$R\ret_chainL_s42.pt" --labels gold --seed 42 --epochs 3 --patience 3 --lr 1e-4 --init "$R\ret_full_gte_s42.pt" --chain-dir $C --chain-weight 0.001 --chain-loss listwise --chain-norm len --val-metric star50 }
foreach ($sp in @("test", "val", "hardval")) {
  if (-not (Test-Path "$R\scores_chainL_${sp}_s42.pkl")) { & $py retriever.py infer --pkl "$P\$sp.pkl" --emb-dir $E --ckpt "$R\ret_chainL_s42.pt" --out "$R\scores_chainL_${sp}_s42.pkl" | Select-String "saved" }
}
"=== decoders on chainL scores (cfg2_val) ==="
& $py final_eval.py --pkl "$P\test.pkl" --scores "$R\scores_chainL_test_s42.pkl" --cfg cfg2_val.json --out-prefix "$R\final_chainL_s42" | Select-String "^K="
while (-not (Select-String -Path "D:\scsa_work\e12c_log.txt" -Pattern "E12c DONE" -Quiet)) { Start-Sleep -Seconds 60 }
while (-not (Select-String -Path "D:\scsa_work\e12b_log.txt" -Pattern "E12b DONE" -Quiet)) { Start-Sleep -Seconds 60 }
"##### [E12d] diagnostics: ceiling, candidate hit, class breakdown #####"
& $py pathtrain_eval.py --pkl "$P\test.pkl" --scores "base=$R\scores_full_gte_test_s42.pkl" "ctrl2=$R\scores_ctrl2_test_s42.pkl" "chain=$R\scores_chain_test_s42.pkl" "chainL=$R\scores_chainL_test_s42.pkl" --sels "base=$R\final2_s42_sel.pkl" "ctrl2=$R\final_ctrl2_s42_sel.pkl" "chain=$R\final_chain_s42_sel.pkl" "chainL=$R\final_chainL_s42_sel.pkl" --out "$R\e12_diag_s42.json"
"##### E12d DONE #####"

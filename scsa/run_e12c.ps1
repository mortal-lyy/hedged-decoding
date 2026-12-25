# E12c: (i) chain-listwise fine-tune with length-normalised cost, lambda=0.1; (ii) control fine-tune (same schedule, BCE only);
# inference + decoders for both; then diagnostics for base / ctrl2 / chain / chainN (waits for E12b).
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"; $C = "$R\chains"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
$train = (((0..2) + (5..21)) | ForEach-Object { "$S\train_s{0:D2}.pkl" -f $_ }) -join ","
"##### [E12c] chain-listwise fine-tune (lambda=0.1, per-edge normalised cost) #####"
if (-not (Test-Path "$R\ret_chainN_s42.pt")) { & $py retriever.py train --train $train --val "$P\hardval.pkl" --emb-dir $E --out "$R\ret_chainN_s42.pt" --labels gold --seed 42 --epochs 4 --patience 4 --lr 1e-4 --init "$R\ret_full_gte_s42.pt" --chain-dir $C --chain-weight 0.1 --chain-loss listwise --chain-norm len --val-metric star50 }
"##### [E12c] control fine-tune (same schedule, BCE only) #####"
if (-not (Test-Path "$R\ret_ctrl2_s42.pt")) { & $py retriever.py train --train $train --val "$P\hardval.pkl" --emb-dir $E --out "$R\ret_ctrl2_s42.pt" --labels gold --seed 42 --epochs 4 --patience 4 --lr 1e-4 --init "$R\ret_full_gte_s42.pt" --val-metric star50 }
foreach ($v in @("chainN", "ctrl2")) {
  foreach ($sp in @("test", "val", "hardval")) {
    if (-not (Test-Path "$R\scores_${v}_${sp}_s42.pkl")) { & $py retriever.py infer --pkl "$P\$sp.pkl" --emb-dir $E --ckpt "$R\ret_${v}_s42.pt" --out "$R\scores_${v}_${sp}_s42.pkl" | Select-String "saved" }
  }
  "=== decoders on $v scores (cfg2_val) ==="
  & $py final_eval.py --pkl "$P\test.pkl" --scores "$R\scores_${v}_test_s42.pkl" --cfg cfg2_val.json --out-prefix "$R\final_${v}_s42" | Select-String "^K="
}
while (-not (Select-String -Path "D:\scsa_work\e12b_log.txt" -Pattern "E12b DONE" -Quiet)) { Start-Sleep -Seconds 60 }
"##### [E12c] diagnostics: ceiling, candidate hit, class breakdown #####"
& $py pathtrain_eval.py --pkl "$P\test.pkl" --scores "base=$R\scores_full_gte_test_s42.pkl" "ctrl2=$R\scores_ctrl2_test_s42.pkl" "chain=$R\scores_chain_test_s42.pkl" "chainN=$R\scores_chainN_test_s42.pkl" --sels "base=$R\final2_s42_sel.pkl" "ctrl2=$R\final_ctrl2_s42_sel.pkl" "chain=$R\final_chain_s42_sel.pkl" "chainN=$R\final_chainN_s42_sel.pkl" --out "$R\e12_diag_s42.json"
"##### E12c DONE #####"

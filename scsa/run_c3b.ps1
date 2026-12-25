# C3b: answer-label listwise objective (the objective that works on CWQ): CWQ 3 seeds (lhdL_cwq) and GTSQA seeds 43/44 (lhdL; seed 42 = f_label).
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
while (-not (Select-String -Path "D:\scsa_work\c3_log.txt" -Pattern "C3 DONE" -Quiet)) { Start-Sleep -Seconds 60 }
foreach ($sd in @(42, 43, 44)) {
  "##### [C3b] CWQ seed ${sd}: label objective #####"
  $feats = ((0..5) | ForEach-Object { "$L\featsU_cwq_train_s{0:D2}_s$sd.pkl" -f $_ }) -join ","
  if (-not (Test-Path "$L\lhdL_cwq_s$sd.pt")) { & $py lhd_train.py train --feats $feats --val-feats "$L\featsU_cwq_val_s$sd.pkl" --val-pkl "$P\cwq_val.pkl" --val-scores "$R\scores_cwq_val_s$sd.pkl" --out "$L\lhdL_cwq_s$sd.pt" --epochs 6 --eps 0.01 --objective label | Select-String "best" }
  & $py lhd_train.py select --feats "$L\featsU_cwq_test_s$sd.pkl" --pkl "$P\cwq_test.pkl" --scores "$R\scores_cwq_test_s$sd.pkl" --ckpt "$L\lhdL_cwq_s$sd.pt" --out "$L\sel_lhdL_cwq_s$sd.pkl" --ref-sel "$R\final_cwq_s${sd}_sel.pkl" --ref-vhd "$R\sel_vhd_cwq_s$sd.pkl" --fixed-cfg "$L\fixed_cfg_cwq_s$sd.json" --metrics "$L\metrics_lhdL_cwq_s$sd.json" | Select-String "^K= *(25|50|100) ALL"
}
$ids = (0..2) + (5..21)
foreach ($sd in @(43, 44)) {
  "##### [C3b] GTSQA seed ${sd}: label objective #####"
  $feats = (($ids | ForEach-Object { "$L\featsU_train_s{0:D2}_s$sd.pkl" -f $_ }) + @("$L\featsU_heldout_s$sd.pkl")) -join ","
  if (-not (Test-Path "$L\lhdL_s$sd.pt")) { & $py lhd_train.py train --feats $feats --val-feats "$L\featsU_hardval_s$sd.pkl" --val-pkl "$P\hardval.pkl" --val-scores "$R\scores_hardval_s$sd.pkl" --out "$L\lhdL_s$sd.pt" --epochs 6 --eps 0.01 --objective label | Select-String "best" }
  & $py lhd_train.py select --feats "$L\featsU_test_s$sd.pkl" --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s$sd.pkl" --ckpt "$L\lhdL_s$sd.pt" --out "$L\sel_lhdL_s$sd.pkl" --ref-sel "$R\final2_s${sd}_sel.pkl" --ref-vhd "$R\sel_vhd_s$sd.pkl" --fixed-cfg "$L\fixed_cfg_s$sd.json" --metrics "$L\metrics_lhdL_s$sd.json" | Select-String "^K= *(25|50|100) ALL"
}
Copy-Item "$L\metrics_f_label_s42.json" "$L\metrics_lhdL_s42.json" -Force
"##### C3b DONE #####"

# K-specific training of the weight network (GTSQA, featsU, 3 seeds): one network per budget, selected on hard-val at that K.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
$ids = (0..2) + (5..21)
foreach ($sd in @(42, 43, 44)) {
  $feats = (($ids | ForEach-Object { "$L\featsU_train_s{0:D2}_s$sd.pkl" -f $_ }) + @("$L\featsU_heldout_s$sd.pkl")) -join ","
  $hv = "$L\featsU_hardval_s$sd.pkl"; $te = "$L\featsU_test_s$sd.pkl"; $fixed = "$L\fixed_cfg_s$sd.json"
  foreach ($K in @(25, 50, 100)) {
    "##### [K] seed ${sd} K=$K #####"
    if (-not (Test-Path "$L\lhdK${K}_s$sd.pt")) { & $py lhd_train.py train --feats $feats --val-feats $hv --val-pkl "$P\hardval.pkl" --val-scores "$R\scores_hardval_s$sd.pkl" --out "$L\lhdK${K}_s$sd.pt" --epochs 6 --eps 0.01 --objective recall --train-ks $K --select-k $K | Select-String "best" }
    & $py lhd_train.py select --feats $te --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s$sd.pkl" --ckpt "$L\lhdK${K}_s$sd.pt" --out "$L\sel_lhdK${K}_s$sd.pkl" --ref-sel "$R\final2_s${sd}_sel.pkl" --ref-vhd "$R\sel_vhd_s$sd.pkl" --fixed-cfg $fixed --metrics "$L\metrics_lhdK${K}_s$sd.json" | Select-String "^K= *$K ALL"
  }
}
"##### K DONE #####"

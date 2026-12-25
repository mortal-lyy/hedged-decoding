# E13p: configuration policy (learned choice of hedging configuration per question). Waits for the grids (E13g).
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"; $G = "$L\grid"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
while (-not (Select-String -Path "D:\scsa_work\e13g_log.txt" -Pattern "E13g DONE" -Quiet)) { Start-Sleep -Seconds 60 }
while (-not (Test-Path "$L\feats_heldout_s42.pkl")) { Start-Sleep -Seconds 30 }
$grids = ((((0..2) + (5..21)) | ForEach-Object { "$G\grid_train_s{0:D2}_s42.json" -f $_ }) + @("$G\grid_rr_s42.json", "$G\grid_rrx_s42.json", "$G\grid_val_s42.json")) -join ","
$feats = ((((0..2) + (5..21)) | ForEach-Object { "$L\feats_train_s{0:D2}_s42.pkl" -f $_ }) + @("$L\feats_heldout_s42.pkl")) -join ","
$hvg = "$R\lhd_oracle_hardval_s42.json"; $hv = "$R\lhd_feats_hardval_s42.pkl"
$teg = "$R\lhd_oracle_s42.json"; $te = "$R\lhd_feats_test_s42.pkl"
$fixed = '{\"25\":\"u3|10|0.3\",\"50\":\"u3|20|0.3\",\"100\":\"6|10|0.3\"}'
"##### [E13p] policy training #####"
"=== P1: all training questions ==="
& $py lhd_policy.py train --grid $grids --feats $feats --val-grid $hvg --val-feats $hv --out "$L\pol_p1_s42.pt" --epochs 60
"=== P2: hard-only (questions where configurations differ) ==="
& $py lhd_policy.py train --grid $grids --feats $feats --val-grid $hvg --val-feats $hv --out "$L\pol_p2_s42.pt" --epochs 60 --hard-only
"##### [E13p] selection on test #####"
foreach ($v in @("pol_p1", "pol_p2")) {
  "=== $v ==="
  & $py lhd_policy.py select --grid $teg --feats $te --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s42.pkl" --ckpt "$L\${v}_s42.pt" --out "$L\sel_${v}_s42.pkl" --ref-sel "$R\final2_s42_sel.pkl" --ref-vhd "$R\sel_vhd_s42.pkl" --fixed-cfg $fixed --metrics "$L\metrics_${v}_s42.json"
}
"##### E13p DONE #####"

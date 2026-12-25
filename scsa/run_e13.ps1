# E13: learned hedged decoding on the seed-42 base scorer: features for all training shards + val, training (recall objective,
# label objective, no temperature, data-size curve), selection on test with fixed-weight baselines and bootstrap.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $R = "D:\scsa_work\runs"; $H = "$R\hn"; $L = "$R\lhd"
New-Item -ItemType Directory -Force $L | Out-Null
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
while (-not (Select-String -Path "D:\scsa_work\e12a_log.txt" -Pattern "E12a DONE" -Quiet)) { Start-Sleep -Seconds 30 }
"##### [E13a] hypothesis features on training shards (base seed-42 scores) #####"
foreach ($i in ((0..2) + (5..21))) {
  $sh = "$S\train_s{0:D2}.pkl" -f $i; $sc = "$H\scores_train_s{0:D2}.pkl" -f $i; $o = "$L\feats_train_s{0:D2}_s42.pkl" -f $i
  if (-not (Test-Path $o)) { & $py lhd_build.py --pkl $sh --scores $sc --out $o --workers 6 | Select-String "questions" }
}
if (-not (Test-Path "$L\feats_val_s42.pkl")) { & $py lhd_build.py --pkl "$P\val.pkl" --scores "$R\scores_full_gte_val_s42.pkl" --out "$L\feats_val_s42.pkl" --workers 6 | Select-String "questions" }
$feats = (((0..2) + (5..21)) | ForEach-Object { "$L\feats_train_s{0:D2}_s42.pkl" -f $_ }) -join ","
$hv = "$R\lhd_feats_hardval_s42.pkl"; $te = "$R\lhd_feats_test_s42.pkl"
$fixed = '{\"25\":\"u3|10|0.3\",\"50\":\"u3|20|0.3\",\"100\":\"6|10|0.3\"}'
"##### [E13b] training #####"
"=== LHD (recall objective, temperature head) ==="
& $py lhd_train.py train --feats $feats --val-feats $hv --val-pkl "$P\hardval.pkl" --val-scores "$R\scores_hardval_s42.pkl" --out "$L\lhd_s42.pt" --epochs 12
"=== ablation: answer-label listwise objective (HHR objective) ==="
& $py lhd_train.py train --feats $feats --val-feats $hv --val-pkl "$P\hardval.pkl" --val-scores "$R\scores_hardval_s42.pkl" --out "$L\lhd_label_s42.pt" --epochs 8 --objective label
"=== ablation: no temperature head ==="
& $py lhd_train.py train --feats $feats --val-feats $hv --val-pkl "$P\hardval.pkl" --val-scores "$R\scores_hardval_s42.pkl" --out "$L\lhd_notemp_s42.pt" --epochs 8 --no-temp
"=== data-size curve: 1400 / 4200 training questions ==="
& $py lhd_train.py train --feats $feats --val-feats $hv --val-pkl "$P\hardval.pkl" --val-scores "$R\scores_hardval_s42.pkl" --out "$L\lhd_n1400_s42.pt" --epochs 12 --max-train 1400
& $py lhd_train.py train --feats $feats --val-feats $hv --val-pkl "$P\hardval.pkl" --val-scores "$R\scores_hardval_s42.pkl" --out "$L\lhd_n4200_s42.pt" --epochs 12 --max-train 4200
"##### [E13c] selection on test #####"
foreach ($v in @("lhd", "lhd_label", "lhd_notemp", "lhd_n1400", "lhd_n4200")) {
  "=== $v ==="
  & $py lhd_train.py select --feats $te --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s42.pkl" --ckpt "$L\${v}_s42.pt" --out "$L\sel_${v}_s42.pkl" --ref-sel "$R\final2_s42_sel.pkl" --ref-vhd "$R\sel_vhd_s42.pkl" --fixed-cfg $fixed --metrics "$L\metrics_${v}_s42.json"
}
"##### E13 DONE #####"

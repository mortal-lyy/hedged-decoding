# M1: final main method without ranker ("lhdB": base candidate set, label objective, eps 0.01, temperature) — GTSQA 3 seeds + ablations (seed 42).
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
$ids = (0..2) + (5..21)
function Sel($name, $sd, $te) {
  & $py lhd_train.py select --feats $te --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s$sd.pkl" --ckpt "$L\${name}_s$sd.pt" --out "$L\sel_${name}_s$sd.pkl" --ref-sel "$R\final2_s${sd}_sel.pkl" --ref-vhd "$R\sel_vhd_s$sd.pkl" --fixed-cfg "$L\fixed_cfg_s$sd.json" --metrics "$L\metrics_${name}_s$sd.json" | Select-String "^K= *(25|50|100) ALL"
}
foreach ($sd in @(42, 43, 44)) {
  "##### [M1] GTSQA seed ${sd}: lhdB #####"
  $feats = (($ids | ForEach-Object { "$L\feats_train_s{0:D2}_s$sd.pkl" -f $_ }) + @("$L\feats_heldout_s$sd.pkl")) -join ","
  $hv = if ($sd -eq 42) { "$R\lhd_feats_hardval_s42.pkl" } else { "$L\feats_hardval_s$sd.pkl" }
  $te = if ($sd -eq 42) { "$R\lhd_feats_test_s42.pkl" } else { "$L\feats_test_s$sd.pkl" }
  if (-not (Test-Path "$L\lhdB_s$sd.pt")) { & $py lhd_train.py train --feats $feats --val-feats $hv --val-pkl "$P\hardval.pkl" --val-scores "$R\scores_hardval_s$sd.pkl" --out "$L\lhdB_s$sd.pt" --epochs 6 --eps 0.01 --objective label | Select-String best }
  Sel "lhdB" $sd $te
  if ($sd -eq 42) {
    "##### [M1] ablations seed 42 #####"
    $VP = "$P\hardval.pkl"; $VS = "$R\scores_hardval_s42.pkl"
    "=== bB_eps0 ===";   if (-not (Test-Path "$L\bB_eps0_s42.pt"))   { & $py lhd_train.py train --feats $feats --val-feats $hv --val-pkl $VP --val-scores $VS --out "$L\bB_eps0_s42.pt"   --epochs 6 --eps 0.0  --objective label | Select-String best }; Sel "bB_eps0" 42 $te
    "=== bB_eps03 ===";  if (-not (Test-Path "$L\bB_eps03_s42.pt"))  { & $py lhd_train.py train --feats $feats --val-feats $hv --val-pkl $VP --val-scores $VS --out "$L\bB_eps03_s42.pt"  --epochs 6 --eps 0.03 --objective label | Select-String best }; Sel "bB_eps03" 42 $te
    "=== bB_notemp ==="; if (-not (Test-Path "$L\bB_notemp_s42.pt")) { & $py lhd_train.py train --feats $feats --val-feats $hv --val-pkl $VP --val-scores $VS --out "$L\bB_notemp_s42.pt" --epochs 6 --eps 0.01 --objective label --no-temp | Select-String best }; Sel "bB_notemp" 42 $te
    "=== bB_recall ==="; if (-not (Test-Path "$L\bB_recall_s42.pt")) { & $py lhd_train.py train --feats $feats --val-feats $hv --val-pkl $VP --val-scores $VS --out "$L\bB_recall_s42.pt" --epochs 6 --eps 0.01 --objective recall | Select-String best }; Sel "bB_recall" 42 $te
    "=== bB_triple ==="; if (-not (Test-Path "$L\bB_triple_s42.pt")) { & $py lhd_train.py train --feats $feats --val-feats $hv --val-pkl $VP --val-scores $VS --out "$L\bB_triple_s42.pt" --epochs 6 --eps 0.01 --objective triple --beta 0.5 | Select-String best }; Sel "bB_triple" 42 $te
    "=== bB_n1400 ===";  if (-not (Test-Path "$L\bB_n1400_s42.pt"))  { & $py lhd_train.py train --feats $feats --val-feats $hv --val-pkl $VP --val-scores $VS --out "$L\bB_n1400_s42.pt"  --epochs 6 --eps 0.01 --objective label --max-train 1400 | Select-String best }; Sel "bB_n1400" 42 $te
  }
}
"##### M1 DONE #####"

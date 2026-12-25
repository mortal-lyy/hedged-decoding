# A4 (fixed): ablations of the final main method (label objective) on GTSQA seed 42, explicit commands.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
$ids = (0..2) + (5..21); $sd = 42
$fU = (($ids | ForEach-Object { "$L\featsU_train_s{0:D2}_s$sd.pkl" -f $_ }) + @("$L\featsU_heldout_s$sd.pkl")) -join ","
$fR = (($ids | ForEach-Object { "$L\featsR_train_s{0:D2}_s$sd.pkl" -f $_ }) + @("$L\featsR_heldout_s$sd.pkl")) -join ","
$hvU = "$L\featsU_hardval_s$sd.pkl"; $teU = "$L\featsU_test_s$sd.pkl"; $hvR = "$L\featsR_hardval_s$sd.pkl"; $teR = "$L\featsR_test_s$sd.pkl"
$fixed = "$L\fixed_cfg_s$sd.json"; $VP = "$P\hardval.pkl"; $VS = "$R\scores_hardval_s$sd.pkl"
function Sel($name, $te) {
  & $py lhd_train.py select --feats $te --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s$sd.pkl" --ckpt "$L\${name}_s$sd.pt" --out "$L\sel_${name}_s$sd.pkl" --ref-sel "$R\final2_s${sd}_sel.pkl" --ref-vhd "$R\sel_vhd_s$sd.pkl" --fixed-cfg $fixed --metrics "$L\metrics_${name}_s$sd.json" | Select-String "^K= *(25|50|100) ALL"
}
"=== aL_eps0 ==="
if (-not (Test-Path "$L\aL_eps0_s$sd.pt")) { & $py lhd_train.py train --feats $fU --val-feats $hvU --val-pkl $VP --val-scores $VS --out "$L\aL_eps0_s$sd.pt" --epochs 6 --eps 0.0 --objective label | Select-String best }
Sel "aL_eps0" $teU
"=== aL_baseset ==="
if (-not (Test-Path "$L\aL_baseset_s$sd.pt")) { & $py lhd_train.py train --feats $fR --val-feats $hvR --val-pkl $VP --val-scores $VS --out "$L\aL_baseset_s$sd.pt" --epochs 6 --eps 0.01 --objective label | Select-String best }
Sel "aL_baseset" $teR
"=== aL_norank ==="
if (-not (Test-Path "$L\aL_norank_s$sd.pt")) { & $py lhd_train.py train --feats $fU --val-feats $hvU --val-pkl $VP --val-scores $VS --out "$L\aL_norank_s$sd.pt" --epochs 6 --eps 0.01 --objective label --drop-feats 19 20 21 22 23 | Select-String best }
Sel "aL_norank" $teU
"=== aL_eps03 ==="
if (-not (Test-Path "$L\aL_eps03_s$sd.pt")) { & $py lhd_train.py train --feats $fU --val-feats $hvU --val-pkl $VP --val-scores $VS --out "$L\aL_eps03_s$sd.pt" --epochs 6 --eps 0.03 --objective label | Select-String best }
Sel "aL_eps03" $teU
"=== aL_notemp ==="
if (-not (Test-Path "$L\aL_notemp_s$sd.pt")) { & $py lhd_train.py train --feats $fU --val-feats $hvU --val-pkl $VP --val-scores $VS --out "$L\aL_notemp_s$sd.pt" --epochs 6 --eps 0.01 --objective label --no-temp | Select-String best }
Sel "aL_notemp" $teU
"##### A4 DONE #####"

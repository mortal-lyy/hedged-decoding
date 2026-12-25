# Group F: ablations of the learned-weight network on the final system (union hypothesis set + ranker features), seed 42. Waits for A'.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
while (-not (Select-String -Path "D:\scsa_work\a2_log.txt" -Pattern "A' DONE" -Quiet)) { Start-Sleep -Seconds 60 }
$ids = (0..2) + (5..21); $sd = 42
$feats = (($ids | ForEach-Object { "$L\featsU_train_s{0:D2}_s$sd.pkl" -f $_ }) + @("$L\featsU_heldout_s$sd.pkl")) -join ","
$hv = "$L\featsU_hardval_s$sd.pkl"; $te = "$L\featsU_test_s$sd.pkl"; $fixed = "$L\fixed_cfg_s$sd.json"
$V = @("--val-feats", $hv, "--val-pkl", "$P\hardval.pkl", "--val-scores", "$R\scores_hardval_s$sd.pkl")
$runs = @(
  @("f_eps0",   @("--eps", "0.0", "--objective", "recall")),
  @("f_eps003", @("--eps", "0.003", "--objective", "recall")),
  @("f_eps03",  @("--eps", "0.03", "--objective", "recall")),
  @("f_label",  @("--eps", "0.01", "--objective", "label")),
  @("f_triple", @("--eps", "0.01", "--objective", "triple", "--beta", "0.5")),
  @("f_notemp", @("--eps", "0.01", "--objective", "recall", "--no-temp")),
  @("f_n1400",  @("--eps", "0.01", "--objective", "recall", "--max-train", "1400")),
  @("f_n4200",  @("--eps", "0.01", "--objective", "recall", "--max-train", "4200"))
)
foreach ($r in $runs) {
  $name = $r[0]; $opts = $r[1]
  "=== $name ==="
  if (-not (Test-Path "$L\${name}_s$sd.pt")) { & $py lhd_train.py train --feats $feats @V --out "$L\${name}_s$sd.pt" --epochs 6 @opts | Select-String "best" }
  & $py lhd_train.py select --feats $te --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s$sd.pkl" --ckpt "$L\${name}_s$sd.pt" --out "$L\sel_${name}_s$sd.pkl" --ref-sel "$R\final2_s${sd}_sel.pkl" --ref-vhd "$R\sel_vhd_s$sd.pkl" --fixed-cfg $fixed --metrics "$L\metrics_${name}_s$sd.json" | Select-String "^K= *(25|50|100) ALL|mean temperature"
}
"##### F DONE #####"

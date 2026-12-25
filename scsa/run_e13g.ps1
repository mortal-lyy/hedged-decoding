# E13g: per-question grid recalls (48 hedging configurations) on training shards and held-out sets, for the configuration policy.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $R = "D:\scsa_work\runs"; $H = "$R\hn"; $G = "$R\lhd\grid"
New-Item -ItemType Directory -Force $G | Out-Null
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
"##### [E13g] grid on held-out sets #####"
& $py lhd_oracle.py --pkl "$P\rr_train.pkl" --scores "$R\scores_full_gte_rr_s42.pkl" --out "$G\grid_rr_s42.json" --workers 6 | Select-String "^K=|done"
& $py lhd_oracle.py --pkl "$P\rr_extra.pkl" --scores "$R\scores_full_gte_rrx_s42.pkl" --out "$G\grid_rrx_s42.json" --workers 6 | Select-String "^K=|done"
& $py lhd_oracle.py --pkl "$P\val.pkl" --scores "$R\scores_full_gte_val_s42.pkl" --out "$G\grid_val_s42.json" --workers 6 | Select-String "^K=|done"
"##### [E13g] grid on training shards #####"
foreach ($i in ((0..2) + (5..21))) {
  $sh = "$S\train_s{0:D2}.pkl" -f $i; $sc = "$H\scores_train_s{0:D2}.pkl" -f $i; $o = "$G\grid_train_s{0:D2}_s42.json" -f $i
  if (-not (Test-Path $o)) { & $py lhd_oracle.py --pkl $sh --scores $sc --out $o --workers 6 | Select-String "K= 50 ALL|done" }
}
"##### E13g DONE #####"

# E12a: reference chains + decoder-mined competing chains on all training shards (seed-42 base scorer scores), val and test.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $R = "D:\scsa_work\runs"; $H = "$R\hn"; $C = "$R\chains"
New-Item -ItemType Directory -Force $C | Out-Null
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
"##### [E12a] chain mining #####"
foreach ($i in ((0..2) + (5..21))) {
  $sh = "$S\train_s{0:D2}.pkl" -f $i; $sc = "$H\scores_train_s{0:D2}.pkl" -f $i; $o = "$C\chains_train_s{0:D2}.pkl" -f $i
  if (-not (Test-Path $o)) { & $py pathtrain_chains.py --pkl $sh --scores $sc --out $o --workers 8 | Select-String "questions" }
}
& $py pathtrain_chains.py --pkl "$P\val.pkl" --scores "$R\scores_full_gte_val_s42.pkl" --out "$C\chains_val.pkl" --workers 8 | Select-String "questions"
& $py pathtrain_chains.py --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s42.pkl" --out "$C\chains_test.pkl" --workers 8 | Select-String "questions"
"##### E12a DONE #####"

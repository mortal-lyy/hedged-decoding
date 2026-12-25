# Server prep: preprocess the remaining CWQ training parquet shards (6..17) into record pickles, same recipe as
# run_item5.ps1 (prep_webqsp.py, id offset 600000 + 10000*i). CPU only; writes new files, touches nothing existing.
# Log: D:\scsa_work\runs\ext\z22_cwq_full_prep_log.txt
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $C = "D:\scsa_work\data\cwq\data"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"; $env:KMP_DUPLICATE_LIB_OK = "TRUE"
Start-Transcript -Path "D:\scsa_work\runs\ext\z22_cwq_full_prep_log.txt" -Append
"##### [Z22] CWQ full-train prep start $(Get-Date -Format s) #####"
foreach ($i in 6..17) {
  $o = "$P\shards\cwq_train_s{0:D2}.pkl" -f $i
  if (Test-Path $o) { "skip $o"; continue }
  $f = (Get-ChildItem ("$C\train-{0:D5}-*.parquet" -f $i) | Select-Object -First 1).FullName
  $tmp = "$o.tmp"
  & $py prep_webqsp.py --parquets $f --out $tmp --id-offset (600000 + 10000 * $i) | Select-String "records=|mean edges"
  if ($LASTEXITCODE -eq 0 -and (Test-Path $tmp)) { Move-Item $tmp $o; "wrote $o $(Get-Date -Format s)" } else { "FAILED shard $i" }
}
"##### [Z22] DONE $(Get-Date -Format s) #####"
Stop-Transcript

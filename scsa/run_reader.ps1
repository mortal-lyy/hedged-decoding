# Reader evaluation with DeepSeek on the full test set. Run from C:\Users\user\scsa
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"
Set-Location "C:\Users\user\scsa"
"=== no evidence ==="
& $py reader.py --pkl "$P\test.pkl" --sel "$R\sel_gold_s42.pkl" --strategy topk --k 50 --no-evidence --out "$R\reader_noevidence.json" --workers 8
foreach ($st in @("topk", "star", "scsa", "scsa_oracle")) {
  "=== $st K=50 ==="
  & $py reader.py --pkl "$P\test.pkl" --sel "$R\sel_gold_s42.pkl" --strategy $st --k 50 --out "$R\reader_${st}_50.json" --workers 8
}
foreach ($st in @("topk", "scsa")) {
  "=== $st K=100 ==="
  & $py reader.py --pkl "$P\test.pkl" --sel "$R\sel_gold_s42.pkl" --strategy $st --k 100 --out "$R\reader_${st}_100.json" --workers 8
}
"=== DONE READER ==="

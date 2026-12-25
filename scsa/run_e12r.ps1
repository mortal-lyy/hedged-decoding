# E12r: DeepSeek reader on the structure-hedged hybrid selections (seed 42): K=25 (m=10) and K=50 (m=20).
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"
"=== deepseek hybrid K=25 (m=10) ==="
& $py reader.py --pkl "$P\test.pkl" --sel "$R\sel_hyb_chain_m10_s42.pkl" --strategy hyb --k 25 --out "$R\readerD_hyb_25_r1.json" --workers 6 | Select-String "EM-Hits|tokens|jobs"
"=== deepseek hybrid K=50 (m=20) ==="
& $py reader.py --pkl "$P\test.pkl" --sel "$R\sel_hyb_chain_m20_s42.pkl" --strategy hyb --k 50 --out "$R\readerD_hyb_50_r1.json" --workers 6 | Select-String "EM-Hits|tokens|jobs"
"##### E12r DONE #####"

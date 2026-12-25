# Stacking (ranker shortlist + VHD) for seeds 43/44 + DeepSeek readers @25/@50 for vhdS on all three seeds.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $RK = "$R\rank"
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"
foreach ($sd in @(43, 44)) {
  "##### [B3] stacking seed $sd #####"
  if (-not (Test-Path "$R\vhdS_gtsqa_s${sd}_metrics.json")) { & $py vhd.py run --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s$sd.pkl" --rank-scores "$RK\rank_test_s$sd.pkl" --tag "gtsqa_s${sd}_stack" --variant vhd3 --n_e 10 --cfg cfg_vhd_vhd3.json --out-metrics "$R\vhdS_gtsqa_s${sd}_metrics.json" --sel "$R\sel_vhdS_s$sd.pkl" --sel-key vhdS --workers 6 }
  foreach ($k in @(25, 50)) {
    if (-not (Test-Path "$R\readerD_vhdS_${k}_s$sd.json")) { & $py reader.py --pkl "$P\test.pkl" --sel "$R\sel_vhdS_s$sd.pkl" --strategy vhdS --k $k --out "$R\readerD_vhdS_${k}_s$sd.json" --workers 6 | Select-String "EM-Hits|tokens" }
  }
}
"##### B3 DONE #####"

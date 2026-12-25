# Group D (part 1): DeepSeek readers for the ranker line (hybrid, seeds 43/44) and learned weights (lhdU, seed 42); CWQ/WebQSP full-test
# hybrid selections (incl. no-reference questions) + readers + standard Hit/F1; then group B (stacking) to limit API concurrency.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"; $RK = "$R\rank"
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"
"##### [D1] DeepSeek readers: hybrid seeds 43/44, lhdU seed 42 #####"
foreach ($sd in @(43, 44)) {
  foreach ($pair in @(@(25, 10), @(50, 20))) {
    $k = $pair[0]; $m = $pair[1]
    if (-not (Test-Path "$R\readerD_hyb_${k}_s$sd.json")) { & $py reader.py --pkl "$P\test.pkl" --sel "$R\sel_hyb_chain_m${m}_s$sd.pkl" --strategy hyb --k $k --out "$R\readerD_hyb_${k}_s$sd.json" --workers 6 | Select-String "EM-Hits|tokens" }
  }
}
foreach ($k in @(25, 50)) {
  if (-not (Test-Path "$R\readerD_lhdU_${k}_s42.json")) { & $py reader.py --pkl "$P\test.pkl" --sel "$L\sel_lhdU_s42.pkl" --strategy lhd --k $k --out "$R\readerD_lhdU_${k}_s42.json" --workers 6 | Select-String "EM-Hits|tokens" }
}
"##### [D3] CWQ / WebQSP full-test hybrid selections + readers + Hit/F1 #####"
if (-not (Test-Path "$R\sel_hyb_cwq_all_s42.pkl")) { & $py pathtrain_hybrid2.py --pkl "$P\cwq_test.pkl" --base "$R\scores_cwq_test_s42.pkl" --rankers "chain=$RK\rank_cwq_test_s42.pkl" --cfg "10,1.0" --out "$R\c1_hybrid_cwq_all_m10_s42.json" --sel "$R\sel_hyb_cwq_all_s42.pkl" --include-nogold --workers 6 | Select-String "== ALL|  chain\|" }
if (-not (Test-Path "$R\reader_cwq_hyb_50.json")) { & $py reader.py --pkl "$P\cwq_test.pkl" --sel "$R\sel_hyb_cwq_all_s42.pkl" --strategy hyb --k 50 --out "$R\reader_cwq_hyb_50.json" --workers 6 | Select-String "EM-Hits|tokens|jobs" }
if (-not (Test-Path "$R\sel_hyb_webqsp_all_s42.pkl")) { & $py pathtrain_hybrid2.py --pkl "$P\webqsp_test.pkl" --base "$R\scores_webqsp_test_s42.pkl" --rankers "chain=$RK\rank_webqsp_test_s42.pkl" --cfg "10,1.0" --out "$R\c2_hybrid_webqsp_all_m10_s42.json" --sel "$R\sel_hyb_webqsp_all_s42.pkl" --include-nogold --workers 6 | Select-String "== ALL|  chain\|" }
if (-not (Test-Path "$R\reader_webqsp_hyb_50_all.json")) { & $py reader.py --pkl "$P\webqsp_test.pkl" --sel "$R\sel_hyb_webqsp_all_s42.pkl" --strategy hyb --k 50 --out "$R\reader_webqsp_hyb_50_all.json" --workers 6 | Select-String "EM-Hits|tokens|jobs" }
"--- CWQ (full test)"
& $py std_metrics.py --pkl "$P\cwq_test.pkl" --jsons topk=reader_cwq_topk_50.json star=reader_cwq_star_50.json ecd=reader_cwq_ecd_50.json vhd=reader_cwq_vhd3_50.json hyb=reader_cwq_hyb_50.json
"--- WebQSP (full test)"
& $py std_metrics.py --pkl "$P\webqsp_test.pkl" --jsons topk=reader_webqsp_topk_50_all.json star=reader_webqsp_star_50_all.json ecd=reader_webqsp_ecd_50_all.json vhd=reader_webqsp_vhd3_50_all.json hyb=reader_webqsp_hyb_50_all.json
"##### D1/D3 DONE #####"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File C:\Users\user\scsa\run_b.ps1
"##### D+B DONE #####"

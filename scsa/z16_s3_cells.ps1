# S3 cells: stacked selections for CWQ/WebQSP, missing readers (CWQ U, stacked, GTSQA K=100).
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $RK = "$R\rank"
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"; $env:KMP_DUPLICATE_LIB_OK = "TRUE"
"##### [S3] CWQ stacked selection #####"
if (-not (Test-Path "$R\sel_vhdS_cwq_s42.pkl")) {
  & $py vhd.py run --pkl "$P\cwq_test.pkl" --scores "$R\scores_cwq_test_s42.pkl" --rank-scores "$RK\rank_cwq_test_s42.pkl" --tag "cwq_s42_stack" --variant vhd3 --n_e 10 --cfg cfg_vhd_vhd3.json --out-metrics "$R\vhdS_cwq_s42_metrics.json" --sel "$R\sel_vhdS_cwq_s42.pkl" --sel-key vhdS --workers 6
}
"##### [S3] WebQSP stacked selection #####"
if (-not (Test-Path "$R\sel_vhdS_webqsp_s42.pkl")) {
  & $py vhd.py run --pkl "$P\webqsp_test.pkl" --scores "$R\scores_webqsp_test_s42.pkl" --rank-scores "$RK\rank_webqsp_test_s42.pkl" --tag "webqsp_s42_stack" --variant vhd3 --n_e 10 --cfg cfg_vhd_vhd3.json --out-metrics "$R\vhdS_webqsp_s42_metrics.json" --sel "$R\sel_vhdS_webqsp_s42.pkl" --sel-key vhdS --workers 6
}
"##### [S3] readers #####"
foreach ($k in @(25, 50)) {
  if (-not (Test-Path "$R\readerD_vhdS_${k}_cwq.json")) { & $py reader.py --pkl "$P\cwq_test.pkl" --sel "$R\sel_vhdS_cwq_s42.pkl" --strategy vhdS --k $k --out "$R\readerD_vhdS_${k}_cwq.json" --workers 6 | Select-String "EM-Hits|tokens" }
  if (-not (Test-Path "$R\readerD_vhdS_${k}_webqsp.json")) { & $py reader.py --pkl "$P\webqsp_test.pkl" --sel "$R\sel_vhdS_webqsp_s42.pkl" --strategy vhdS --k $k --out "$R\readerD_vhdS_${k}_webqsp.json" --workers 6 | Select-String "EM-Hits|tokens" }
}
if (-not (Test-Path "$R\reader_cwq_lhdU_50.json")) { & $py reader.py --pkl "$P\cwq_test.pkl" --sel "$R\lhd\sel_lhdU_cwq_s42.pkl" --strategy lhd --k 50 --out "$R\reader_cwq_lhdU_50.json" --workers 6 | Select-String "EM-Hits|tokens" }
if (-not (Test-Path "$R\readerD_lhdL_100_s42.json")) { & $py reader.py --pkl "$P\test.pkl" --sel "$R\lhd\sel_lhdLretr_s42.pkl" --strategy lhd --k 100 --out "$R\readerD_lhdL_100_s42.json" --workers 6 | Select-String "EM-Hits|tokens" }
if (-not (Test-Path "$R\readerD_lhdU_100_s42.json")) { & $py reader.py --pkl "$P\test.pkl" --sel "$R\lhd\sel_lhdU_s42.pkl" --strategy lhd --k 100 --out "$R\readerD_lhdU_100_s42.json" --workers 6 | Select-String "EM-Hits|tokens" }
if (-not (Test-Path "$R\readerD_vhdS_100_s42.json")) { & $py reader.py --pkl "$P\test.pkl" --sel "$R\sel_vhdS_s42.pkl" --strategy vhdS --k 100 --out "$R\readerD_vhdS_100_s42.json" --workers 6 | Select-String "EM-Hits|tokens" }
"##### [S3] DONE #####"

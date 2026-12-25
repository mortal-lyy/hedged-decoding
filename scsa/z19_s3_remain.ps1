# S3 remainder: runs after z16 finishes (waits for its DONE marker in the log), to avoid API contention.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"; $env:KMP_DUPLICATE_LIB_OK = "TRUE"
while (-not (Select-String -Path "D:\scsa_work\runs\ext\z16_s3_log.txt" -Pattern "\[S3\] DONE" -Quiet)) { Start-Sleep -Seconds 30 }
"##### [S3x] topk@100 sel + reader (GTSQA) #####"
if (-not (Test-Path "$R\sel_topk_100_s42.pkl")) {
  & $py z18_make_topk_sel.py "$P\test.pkl" "$R\scores_full_gte_test_s42.pkl" "$R\sel_topk_100_s42.pkl" 100
}
if (-not (Test-Path "$R\readerD_topk_100_r1.json")) {
  & $py reader.py --pkl "$P\test.pkl" --sel "$R\sel_topk_100_s42.pkl" --strategy topk --k 100 --out "$R\readerD_topk_100_r1.json" --workers 6 | Select-String "EM-Hits|tokens"
}
"##### [S3x] start-order readers CWQ / WebQSP (lhdL K=50) #####"
if (-not (Test-Path "$R\reader_cwq_lhdL_50_start.json")) {
  & $py z14_reader_order.py --pkl "$P\cwq_test.pkl" --sel "$L\sel_lhdL_cwq_s42.pkl" --strategy lhd --k 50 --out "$R\reader_cwq_lhdL_50_start.json" --workers 6
}
if (-not (Test-Path "$R\reader_webqsp_lhdL_50_all_start.json")) {
  & $py z14_reader_order.py --pkl "$P\webqsp_test.pkl" --sel "$L\sel_lhdL_webqsp_s42.pkl" --strategy lhd --k 50 --out "$R\reader_webqsp_lhdL_50_all_start.json" --workers 6
}
"##### [S3x] DONE #####"

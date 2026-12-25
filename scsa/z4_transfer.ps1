# V3.9: cross-dataset transfer matrix (zero-shot weight transfer). Idempotent.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"; $X = "$R\ext"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"; $env:KMP_DUPLICATE_LIB_OK = "TRUE"

$jobs = @(
  @("gtsqaU->cwq", "$L\featsU_cwq_test_s42.pkl", "$R\scores_cwq_test_s42.pkl", "$L\lhdU_s42.pt", "$L\lhdU_cwq_s42.pt"),
  @("gtsqaL->cwq", "$L\featsU_cwq_test_s42.pkl", "$R\scores_cwq_test_s42.pkl", "$L\lhdL_s42.pt", "$L\lhdL_cwq_s42.pt"),
  @("gtsqaB->cwq", "$L\feats_cwq_test_s42.pkl", "$R\scores_cwq_test_s42.pkl", "$L\lhdB_s42.pt", "$L\lhdB_cwq_s42.pt"),
  @("cwqL->gtsqa", "$L\featsU_test_s42.pkl", "$R\scores_full_gte_test_s42.pkl", "$L\lhdL_cwq_s42.pt", "$L\lhdL_s42.pt"),
  @("cwqU->gtsqa", "$L\featsU_test_s42.pkl", "$R\scores_full_gte_test_s42.pkl", "$L\lhdU_cwq_s42.pt", "$L\lhdU_s42.pt"),
  @("gtsqaL->webqsp", "$L\featsU_webqsp_test_s42.pkl", "$R\scores_webqsp_test_s42.pkl", "$L\lhdL_s42.pt", "$L\lhdL_webqsp_s42.pt"),
  @("webqspL->gtsqa", "$L\featsU_test_s42.pkl", "$R\scores_full_gte_test_s42.pkl", "$L\lhdL_webqsp_s42.pt", "$L\lhdL_s42.pt"),
  @("gtsqaB->webqsp", "$L\feats_webqsp_test_s42.pkl", "$R\scores_webqsp_test_s42.pkl", "$L\lhdB_s42.pt", "$L\lhdB_webqsp_s42.pt")
)
foreach ($j in $jobs) {
  $tag = $j[0]; $o = "$X\p6_$($tag -replace '->','_to_').json"
  if (Test-Path $o) { continue }
  "##### $tag #####"
  & $py p6_transfer.py --feats $j[1] --scores $j[2] --ckpt-src $j[3] --ckpt-tgt $j[4] --out $o
}
"##### Z4 DONE #####"

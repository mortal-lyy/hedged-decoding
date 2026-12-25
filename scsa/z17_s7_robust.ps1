# S7: robustness -- seed 43 degradation/noise on GTSQA sub400, CWQ truncation at N=500.
$py = "C:\ProgramData\anaconda3\python.exe"   # analysis env; builds spawn kcirec workers internally
$kc = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $E = "$R\ext"; $L = "$R\lhd"; $RK = "$R\rank"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"; $env:KMP_DUPLICATE_LIB_OK = "TRUE"
"##### [S7] GTSQA seed43 degradation (lhdL) #####"
if (-not (Test-Path "$E\p8_degrade_lhdL_s43.json")) {
  & $py p8_degrade.py --pkl "$P\test_sub400.pkl" --scores "$R\scores_full_gte_test_s43.pkl" --rank-scores "$RK\rank_test_s43.pkl" --ckpt "$L\lhdL_s43.pt" --ns 100 200 500 1000 0 --tmp "$E\degrade_s43" --out "$E\p8_degrade_lhdL_s43.json"
}
"##### [S7] GTSQA seed43 noise (lhdL) #####"
if (-not (Test-Path "$E\p9_noise_lhdL_s43.json")) {
  & $py p9_noise.py --pkl "$P\test_sub400.pkl" --scores "$R\scores_full_gte_test_s43.pkl" --rank-scores "$RK\rank_test_s43.pkl" --ckpt "$L\lhdL_s43.pt" --ps 0.0 0.1 0.2 0.3 --seed 7 --tmp "$E\noise_s43" --out "$E\p9_noise_lhdL_s43.json"
}
"##### [S7] CWQ truncation N=500 (lhdL s42) #####"
if (-not (Test-Path "$E\p8_degrade_lhdL_cwq_s42.json")) {
  & $py p8_degrade.py --pkl "$P\cwq_test.pkl" --scores "$R\scores_cwq_test_s42.pkl" --rank-scores "$RK\rank_cwq_test_s42.pkl" --ckpt "$L\lhdL_cwq_s42.pt" --ns 100 200 500 0 --tmp "$E\degrade_cwq_s42" --out "$E\p8_degrade_lhdL_cwq_s42.json"
}
"##### [S7] DONE #####"

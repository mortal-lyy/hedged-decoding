# V2/V3 subset experiments on the verified lhdU seed-42 pipeline. Idempotent.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"; $X = "$R\ext"; $RK = "$R\rank"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"; $env:KMP_DUPLICATE_LIB_OK = "TRUE"
$sub = "$P\test_sub400.pkl"; $scores = "$R\scores_full_gte_test_s42.pkl"; $rk = "$RK\rank_test_s42.pkl"; $ck = "$L\lhdU_s42.pt"

if (-not (Test-Path "$X\p8_degrade_lhdU_s42.json")) {
  "##### V2.2 candidate-graph degradation (sub400) #####"
  & $py p8_degrade.py --pkl $sub --scores $scores --rank-scores $rk --ckpt $ck --ns 100 200 500 1000 0 --tmp "$X\degrade_u42" --out "$X\p8_degrade_lhdU_s42.json"
}
if (-not (Test-Path "$X\p9_noise_lhdU_s42.json")) {
  "##### V2.3 wrong-candidate injection (sub400) #####"
  & $py p9_noise.py --pkl $sub --scores $scores --rank-scores $rk --ckpt $ck --ps 0 0.1 0.2 0.3 --tmp "$X\noise_u42" --out "$X\p9_noise_lhdU_s42.json"
}
if (-not (Test-Path "$X\p11_latency_lhdU_s42.json")) {
  "##### V3.1 latency decomposition (sub400) #####"
  & $py p11_latency.py --pkl $sub --scores $scores --rank-scores $rk --ckpt $ck --n 400 --out "$X\p11_latency_lhdU_s42.json"
}
if (-not (Test-Path "$X\p10_eps_lhdU_s42.json")) {
  "##### V2.4 eps sensitivity (full test) #####"
  & $py p10_sens.py --mode eps --pkl "$P\test.pkl" --scores $scores --ckpt $ck --feats "$L\featsU_test_s42.pkl" --out "$X\p10_eps_lhdU_s42.json"
}
"##### Z2 DONE #####"

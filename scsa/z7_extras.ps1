# Extra V2/V3 runs: eps chosen on hard-val, L-variant degradation/noise/latency, m sensitivity, cross-variant ensemble.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"; $X = "$R\ext"; $RK = "$R\rank"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"; $env:KMP_DUPLICATE_LIB_OK = "TRUE"

"##### eps on hard-val (selection set), U and L, three seeds #####"
foreach ($sd in @(42, 43, 44)) {
  foreach ($v in @("U", "L")) {
    $o = "$X\p10_epsval_lhd$v`_s$sd.json"
    if (Test-Path $o) { continue }
    $ck = "$L\lhd$v`_s$sd.pt"
    if (-not (Test-Path $ck)) { continue }
    & $py p10_sens.py --mode eps --pkl "$P\hardval.pkl" --scores "$R\scores_hardval_s$sd.pkl" --ckpt $ck --feats "$L\featsU_hardval_s$sd.pkl" --out $o | Select-String "sweep"
  }
}

"##### L seed-42 subset experiments #####"
$sub = "$P\test_sub400.pkl"; $scores = "$R\scores_full_gte_test_s42.pkl"; $rk = "$RK\rank_test_s42.pkl"; $cl = "$L\lhdL_s42.pt"
if (-not (Test-Path "$X\p8_degrade_lhdL_s42.json")) {
  & $py p8_degrade.py --pkl $sub --scores $scores --rank-scores $rk --ckpt $cl --ns 100 200 500 1000 0 --tmp "$X\degrade_l42" --out "$X\p8_degrade_lhdL_s42.json"
}
if (-not (Test-Path "$X\p9_noise_lhdL_s42.json")) {
  & $py p9_noise.py --pkl $sub --scores $scores --rank-scores $rk --ckpt $cl --ps 0 0.1 0.2 0.3 --tmp "$X\noise_l42" --out "$X\p9_noise_lhdL_s42.json"
}
if (-not (Test-Path "$X\p11_latency_lhdL_s42.json")) {
  & $py p11_latency.py --pkl $sub --scores $scores --rank-scores $rk --ckpt $cl --n 400 --out "$X\p11_latency_lhdL_s42.json"
}

"##### m sensitivity, U seed 42, full test #####"
if (-not (Test-Path "$X\p10_m_lhdU_s42.json")) {
  & $py p10_sens.py --mode m --pkl "$P\test.pkl" --scores $scores --rank-scores $rk --ckpt "$L\lhdU_s42.pt" --ms 5 10 20 30 --tmp "$X\sens_m_u42" --out "$X\p10_m_lhdU_s42.json"
}

"##### cross-variant weight ensemble U+L (same feature space) #####"
if (-not (Test-Path "$X\p15_ensemble_UL_s42.json")) {
  & $py p15_ensemble.py --feats "$L\featsU_test_s42.pkl" --scores $scores --ckpts "$L\lhdU_s42.pt,$L\lhdL_s42.pt" --out "$X\p15_ensemble_UL_s42.json"
}
"##### Z7 DONE #####"

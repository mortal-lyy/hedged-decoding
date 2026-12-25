# M2: lhdB on CWQ (3 seeds): base-only features, training (label), selection; seed 42 full-test reader + Hit/F1.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"
foreach ($sd in @(42, 43, 44)) {
  "##### [M2] CWQ seed ${sd}: base-only features #####"
  foreach ($i in (0..5)) {
    $sh = "$S\cwq_train_s{0:D2}.pkl" -f $i; $sc = "$R\hn\scores_cwq_train_s{0:D2}_s$sd.pkl" -f $i; $o = "$L\feats_cwq_train_s{0:D2}_s$sd.pkl" -f $i
    if (-not (Test-Path $o)) { & $py lhd_build.py --pkl $sh --scores $sc --out $o --workers 5 | Select-String questions }
  }
  foreach ($sp in @("cwq_val", "cwq_test")) {
    if (-not (Test-Path "$L\feats_${sp}_s$sd.pkl")) { & $py lhd_build.py --pkl "$P\$sp.pkl" --scores "$R\scores_${sp}_s$sd.pkl" --out "$L\feats_${sp}_s$sd.pkl" --workers 5 | Select-String questions }
  }
  "##### [M2] CWQ seed ${sd}: training + selection #####"
  $feats = ((0..5) | ForEach-Object { "$L\feats_cwq_train_s{0:D2}_s$sd.pkl" -f $_ }) -join ","
  if (-not (Test-Path "$L\lhdB_cwq_s$sd.pt")) { & $py lhd_train.py train --feats $feats --val-feats "$L\feats_cwq_val_s$sd.pkl" --val-pkl "$P\cwq_val.pkl" --val-scores "$R\scores_cwq_val_s$sd.pkl" --out "$L\lhdB_cwq_s$sd.pt" --epochs 6 --eps 0.01 --objective label | Select-String best }
  & $py lhd_train.py select --feats "$L\feats_cwq_test_s$sd.pkl" --pkl "$P\cwq_test.pkl" --scores "$R\scores_cwq_test_s$sd.pkl" --ckpt "$L\lhdB_cwq_s$sd.pt" --out "$L\sel_lhdB_cwq_s$sd.pkl" --ref-sel "$R\final_cwq_s${sd}_sel.pkl" --ref-vhd "$R\sel_vhd_cwq_s$sd.pkl" --fixed-cfg "$L\fixed_cfg_cwq_s$sd.json" --metrics "$L\metrics_lhdB_cwq_s$sd.json" | Select-String "^K= *(25|50|100) ALL"
}
"##### [M2] CWQ seed 42: full test + reader + Hit/F1 #####"
if (-not (Test-Path "$L\feats_cwq_test_all_s42.pkl")) { & $py lhd_build.py --pkl "$P\cwq_test.pkl" --scores "$R\scores_cwq_test_s42.pkl" --out "$L\feats_cwq_test_all_s42.pkl" --include-nogold --workers 5 | Select-String questions }
& $py lhd_train.py select --feats "$L\feats_cwq_test_all_s42.pkl" --pkl "$P\cwq_test.pkl" --scores "$R\scores_cwq_test_s42.pkl" --ckpt "$L\lhdB_cwq_s42.pt" --out "$L\sel_lhdB_cwq_all_s42.pkl" --metrics "$L\metrics_lhdB_cwq_all_s42.json" | Select-String "^K= *50 ALL"
if (-not (Test-Path "$R\reader_cwq_lhdB_50.json")) { & $py reader.py --pkl "$P\cwq_test.pkl" --sel "$L\sel_lhdB_cwq_all_s42.pkl" --strategy lhd --k 50 --out "$R\reader_cwq_lhdB_50.json" --workers 6 | Select-String "EM-Hits|tokens|jobs" }
& $py std_metrics.py --pkl "$P\cwq_test.pkl" --jsons topk=reader_cwq_topk_50.json star=reader_cwq_star_50.json ecd=reader_cwq_ecd_50.json vhd=reader_cwq_vhd3_50.json hyb=reader_cwq_hyb_50.json lhdL=reader_cwq_lhdL_50.json lhdB=reader_cwq_lhdB_50.json
"##### M2 DONE #####"

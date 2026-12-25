# M3: lhdB on WebQSP (seed 42): base-only features, training (label), selection, full-test reader + Hit/F1.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"
foreach ($sp in @("webqsp_train", "webqsp_val", "webqsp_test")) {
  if (-not (Test-Path "$L\feats_${sp}_s42.pkl")) { & $py lhd_build.py --pkl "$P\$sp.pkl" --scores "$R\scores_${sp}_s42.pkl" --out "$L\feats_${sp}_s42.pkl" --workers 4 | Select-String questions }
}
if (-not (Test-Path "$L\feats_webqsp_test_all_s42.pkl")) { & $py lhd_build.py --pkl "$P\webqsp_test.pkl" --scores "$R\scores_webqsp_test_s42.pkl" --out "$L\feats_webqsp_test_all_s42.pkl" --include-nogold --workers 4 | Select-String questions }
if (-not (Test-Path "$L\lhdB_webqsp_s42.pt")) { & $py lhd_train.py train --feats "$L\feats_webqsp_train_s42.pkl" --val-feats "$L\feats_webqsp_val_s42.pkl" --val-pkl "$P\webqsp_val.pkl" --val-scores "$R\scores_webqsp_val_s42.pkl" --out "$L\lhdB_webqsp_s42.pt" --epochs 6 --eps 0.01 --objective label | Select-String best }
& $py lhd_train.py select --feats "$L\feats_webqsp_test_s42.pkl" --pkl "$P\webqsp_test.pkl" --scores "$R\scores_webqsp_test_s42.pkl" --ckpt "$L\lhdB_webqsp_s42.pt" --out "$L\sel_lhdB_webqsp_s42.pkl" --ref-sel "$R\sel_webqsp_s42.pkl" --ref-vhd "$R\sel_vhd_webqsp_s42.pkl" --fixed-cfg "$L\fixed_cfg_webqsp_s42.json" --metrics "$L\metrics_lhdB_webqsp_s42.json" | Select-String "^K= *(25|50|100) ALL"
& $py lhd_train.py select --feats "$L\feats_webqsp_test_all_s42.pkl" --pkl "$P\webqsp_test.pkl" --scores "$R\scores_webqsp_test_s42.pkl" --ckpt "$L\lhdB_webqsp_s42.pt" --out "$L\sel_lhdB_webqsp_all_s42.pkl" --metrics "$L\metrics_lhdB_webqsp_all_s42.json" | Select-String "^K= *50 ALL"
if (-not (Test-Path "$R\reader_webqsp_lhdB_50_all.json")) { & $py reader.py --pkl "$P\webqsp_test.pkl" --sel "$L\sel_lhdB_webqsp_all_s42.pkl" --strategy lhd --k 50 --out "$R\reader_webqsp_lhdB_50_all.json" --workers 6 | Select-String "EM-Hits|tokens|jobs" }
& $py std_metrics.py --pkl "$P\webqsp_test.pkl" --jsons topk=reader_webqsp_topk_50_all.json star=reader_webqsp_star_50_all.json ecd=reader_webqsp_ecd_50_all.json vhd=reader_webqsp_vhd3_50_all.json hyb=reader_webqsp_hyb_50_all.json lhdL=reader_webqsp_lhdL_50_all.json lhdB=reader_webqsp_lhdB_50_all.json
"##### M3 DONE #####"

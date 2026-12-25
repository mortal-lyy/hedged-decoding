# A3: CWQ main method (lhdL_cwq, seed 42) on the full test set (incl. no-reference questions) -> DeepSeek reader @50 -> Hit/F1.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"; $RK = "$R\rank"
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"
"##### [A3] CWQ full-test features + selection (lhdL_cwq s42) #####"
if (-not (Test-Path "$L\featsU_cwq_test_all_s42.pkl")) { & $py lhd_build.py --pkl "$P\cwq_test.pkl" --scores "$R\scores_cwq_test_s42.pkl" --rank-scores "$RK\rank_cwq_test_s42.pkl" --out "$L\featsU_cwq_test_all_s42.pkl" --include-nogold --workers 5 | Select-String questions }
& $py lhd_train.py select --feats "$L\featsU_cwq_test_all_s42.pkl" --pkl "$P\cwq_test.pkl" --scores "$R\scores_cwq_test_s42.pkl" --ckpt "$L\lhdL_cwq_s42.pt" --out "$L\sel_lhdL_cwq_all_s42.pkl" --ref-sel "$R\final_cwq_s42_sel.pkl" --ref-vhd "$R\sel_vhd_cwq_s42.pkl" --fixed-cfg "$L\fixed_cfg_cwq_s42.json" --metrics "$L\metrics_lhdL_cwq_all_s42.json" | Select-String "^K= *50 ALL"
"##### [A3] CWQ reader + Hit/F1 #####"
if (-not (Test-Path "$R\reader_cwq_lhdL_50.json")) { & $py reader.py --pkl "$P\cwq_test.pkl" --sel "$L\sel_lhdL_cwq_all_s42.pkl" --strategy lhd --k 50 --out "$R\reader_cwq_lhdL_50.json" --workers 6 | Select-String "EM-Hits|tokens|jobs" }
& $py std_metrics.py --pkl "$P\cwq_test.pkl" --jsons topk=reader_cwq_topk_50.json star=reader_cwq_star_50.json ecd=reader_cwq_ecd_50.json vhd=reader_cwq_vhd3_50.json hyb=reader_cwq_hyb_50.json lhdL=reader_cwq_lhdL_50.json
"##### A3 DONE #####"

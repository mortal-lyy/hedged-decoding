# E11x: VHD on the no-reference questions of CWQ / WebQSP + full-test readers + standard metrics (Hit/F1) for the paper table.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"
"##### [E11x] CWQ seed 42 VHD incl. no-reference questions #####"
& $py vhd.py run --pkl "$P\cwq_test.pkl" --scores "$R\scores_cwq_test_s42.pkl" --tag cwq_s42 --variant vhd3 --n_e 10 --cfg cfg_vhd_vhd3.json --out-metrics "$R\vhd3_cwq_s42_all_metrics.json" --sel "$R\sel_vhd_cwq_s42.pkl" --workers 6 --include-nogold
"=== deepseek cwq vhd3 K=50 (full test) ==="
& $py reader.py --pkl "$P\cwq_test.pkl" --sel "$R\sel_vhd_cwq_s42.pkl" --strategy vhd3 --k 50 --out "$R\reader_cwq_vhd3_50.json" --workers 6 | Select-String "EM-Hits|tokens|jobs"
"##### [E11x] WebQSP seed 42 VHD incl. no-reference questions + reader #####"
& $py vhd.py run --pkl "$P\webqsp_test.pkl" --scores "$R\scores_webqsp_test_s42.pkl" --tag webqsp_s42 --variant vhd3 --n_e 10 --cfg cfg_vhd_vhd3.json --out-metrics "$R\vhd3_webqsp_s42_all_metrics.json" --sel "$R\sel_vhd_webqsp_s42.pkl" --workers 6 --include-nogold
"=== deepseek webqsp vhd3 K=50 (full test) ==="
& $py reader.py --pkl "$P\webqsp_test.pkl" --sel "$R\sel_vhd_webqsp_s42.pkl" --strategy vhd3 --k 50 --out "$R\reader_webqsp_vhd3_50_all.json" --workers 6 | Select-String "EM-Hits|tokens|jobs"
"##### [E11x] standard metrics #####"
"--- CWQ (full test)"
& $py std_metrics.py --pkl "$P\cwq_test.pkl" --jsons topk=reader_cwq_topk_50.json star=reader_cwq_star_50.json ecd=reader_cwq_ecd_50.json vhd=reader_cwq_vhd3_50.json
"--- WebQSP (full test)"
& $py std_metrics.py --pkl "$P\webqsp_test.pkl" --jsons topk=reader_webqsp_topk_50_all.json star=reader_webqsp_star_50_all.json ecd=reader_webqsp_ecd_50_all.json vhd=reader_webqsp_vhd3_50_all.json
"##### E11x DONE #####"

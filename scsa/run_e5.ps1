# E5: standard KGQA metrics on FULL CWQ / WebQSP test sets (Hit, F1 as in RoG/GNN-RAG), reader = DeepSeek.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
"##### [E5a] CWQ: selections for ALL 3531 questions (incl. answers-not-in-graph), same decoder configs as item 5 #####"
if (-not (Test-Path "$R\sel_cwq_all_s42.pkl")) { & $py assemble.py --pkl "$P\cwq_test.pkl" --scores "$R\scores_cwq_test_s42.pkl" --ks 50 --out "$R\cwq_all_results_s42.json" --save-sel "$R\sel_cwq_all_s42.pkl" --strategies topk star ecd --top-m 5 --k-sketch 5 --uniform-depth 2 --include-nogold | Select-String "K=" }
foreach ($st in @("topk", "star", "ecd")) { & $py reader.py --pkl "$P\cwq_test.pkl" --sel "$R\sel_cwq_all_s42.pkl" --strategy $st --k 50 --out "$R\reader_cwq_${st}_50.json" --workers 6 | Select-String "jobs|EM-Hits" }
"##### [E5b] WebQSP: selections for ALL 1639 questions #####"
if (-not (Test-Path "$R\sel_webqsp_all_s42.pkl")) { & $py assemble.py --pkl "$P\webqsp_test.pkl" --scores "$R\scores_webqsp_test_s42.pkl" --ks 50 --out "$R\webqsp_all_results_s42.json" --save-sel "$R\sel_webqsp_all_s42.pkl" --strategies topk star ecd --top-m 5 --k-sketch 5 --uniform-depth 2 --include-nogold | Select-String "K=" }
foreach ($st in @("topk", "star", "ecd")) { & $py reader.py --pkl "$P\webqsp_test.pkl" --sel "$R\sel_webqsp_all_s42.pkl" --strategy $st --k 50 --out "$R\reader_webqsp_${st}_50_all.json" --workers 6 | Select-String "jobs|EM-Hits" }
"##### [E5c] standard metrics #####"
"--- CWQ (full test, n=3531)"
& $py std_metrics.py --pkl "$P\cwq_test.pkl" --jsons topk=reader_cwq_topk_50.json star=reader_cwq_star_50.json ecd=reader_cwq_ecd_50.json
"--- WebQSP (full test, n=1639)"
& $py std_metrics.py --pkl "$P\webqsp_test.pkl" --jsons topk=reader_webqsp_topk_50_all.json star=reader_webqsp_star_50_all.json ecd=reader_webqsp_ecd_50_all.json
"##### E5 DONE #####"

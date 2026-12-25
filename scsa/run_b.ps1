# Group B: stacking — ranker top-10 replaces the path-cost part of the VHD shortlist (DeepSeek verifier), seed 42 test; B2 token accounting is in the metrics.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $RK = "$R\rank"
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"
"##### [B1] VHD with ranker shortlist (n_e=10 ranker + 10 relation-path pool), seed 42 #####"
& $py vhd.py run --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s42.pkl" --rank-scores "$RK\rank_test_s42.pkl" --tag gtsqa_s42_stack --variant vhd3 --n_e 10 --cfg cfg_vhd_vhd3.json --out-metrics "$R\vhdS_gtsqa_s42_metrics.json" --sel "$R\sel_vhdS_s42.pkl" --sel-key vhdS --workers 6
"##### [B1b] chain verification only over ranker top-20 (no relation-path call), seed 42 #####"
& $py vhd.py run --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s42.pkl" --rank-scores "$RK\rank_test_s42.pkl" --tag gtsqa_s42_stack2 --variant vhd2 --n_e 20 --cfg cfg_vhd_vhd2.json --out-metrics "$R\vhdS2_gtsqa_s42_metrics.json" --sel "$R\sel_vhdS_s42.pkl" --sel-key vhdS2 --workers 6
"##### B DONE #####"

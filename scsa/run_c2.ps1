# C2 (fixed): WebQSP has its own scorer (ret_webqsp_s42, bge embeddings in data\emb). Mine chains on webqsp_train, train a WebQSP ranker
# (1 epoch, lambda 0.01), hybrid decoding on webqsp_test (gold questions; and full test for the reader), DeepSeek reader @50, Hit/F1.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $E = "D:\scsa_work\data\emb"; $R = "D:\scsa_work\runs"; $C = "$R\chains\webqsp"; $RK = "$R\rank"
New-Item -ItemType Directory -Force $C | Out-Null
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"
"##### [C2] WebQSP ranker #####"
if (-not (Test-Path "$R\scores_webqsp_train_s42.pkl")) { & $py retriever.py infer --pkl "$P\webqsp_train.pkl" --emb-dir $E --ckpt "$R\ret_webqsp_s42.pt" --out "$R\scores_webqsp_train_s42.pkl" | Select-String saved }
if (-not (Test-Path "$C\chains_webqsp_train.pkl")) { & $py pathtrain_chains.py --pkl "$P\webqsp_train.pkl" --scores "$R\scores_webqsp_train_s42.pkl" --out "$C\chains_webqsp_train.pkl" --workers 4 | Select-String questions }
if (-not (Test-Path "$R\ret_chain_webqsp_s42.pt")) { & $py retriever.py train --train "$P\webqsp_train.pkl" --val "$P\webqsp_val.pkl" --emb-dir $E --out "$R\ret_chain_webqsp_s42.pt" --labels gold --seed 42 --epochs 1 --patience 1 --lr 1e-4 --init "$R\ret_webqsp_s42.pt" --chain-dir $C --chain-weight 0.01 --chain-loss listwise --val-metric star50 }
if (-not (Test-Path "$RK\rank_webqsp_test_s42.pkl")) { & $py retriever.py infer --pkl "$P\webqsp_test.pkl" --emb-dir $E --ckpt "$R\ret_chain_webqsp_s42.pt" --out "$RK\rank_webqsp_test_s42.pkl" | Select-String saved }
"##### [C2] hybrid on WebQSP test #####"
foreach ($m in @(5, 10)) {
  & $py pathtrain_hybrid2.py --pkl "$P\webqsp_test.pkl" --base "$R\scores_webqsp_test_s42.pkl" --rankers "chain=$RK\rank_webqsp_test_s42.pkl" --cfg "$m,1.0" --out "$R\c2_hybrid_webqsp_m${m}_s42.json" --sel "$R\sel_hyb_webqsp_m${m}_s42.pkl" --ref-sel "$R\sel_webqsp_s42.pkl" --ref-vhd "$R\sel_vhd_webqsp_s42.pkl" --workers 3 | Select-String "== ALL|  chain|  base"
}
& $py pathtrain_hybrid2.py --pkl "$P\webqsp_test.pkl" --base "$R\scores_webqsp_test_s42.pkl" --rankers "chain=$RK\rank_webqsp_test_s42.pkl" --cfg "10,1.0" --out "$R\c2_hybrid_webqsp_all_m10_s42.json" --sel "$R\sel_hyb_webqsp_all_s42.pkl" --include-nogold --workers 3 | Select-String "== ALL"
& $py reader.py --pkl "$P\webqsp_test.pkl" --sel "$R\sel_hyb_webqsp_all_s42.pkl" --strategy hyb --k 50 --out "$R\reader_webqsp_hyb_50_all.json" --workers 6 | Select-String "EM-Hits|tokens|jobs"
& $py std_metrics.py --pkl "$P\webqsp_test.pkl" --jsons topk=reader_webqsp_topk_50_all.json star=reader_webqsp_star_50_all.json ecd=reader_webqsp_ecd_50_all.json vhd=reader_webqsp_vhd3_50_all.json hyb=reader_webqsp_hyb_50_all.json
"##### C2 DONE #####"

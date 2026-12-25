# WebQSP replication chain (run after chain A frees the GPU). Run from C:\Users\user\scsa
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$env:HF_HUB_OFFLINE = "1"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$P = "D:\scsa_work\data\proc"; $E = "D:\scsa_work\data\emb"; $R = "D:\scsa_work\runs"
Set-Location "C:\Users\user\scsa"
"##### [W1] embed WebQSP labels #####"
& $py embed_cache.py --pkls "$P\webqsp_test.pkl" "$P\webqsp_val.pkl" "$P\webqsp_train.pkl" --out-dir $E --model "D:\scsa_work\models\bge-large-en-v1.5" --bs 512
"##### [W2] train scorer on WebQSP (shortest-path labels, as SubgraphRAG) #####"
& $py retriever.py train --train "$P\webqsp_train.pkl" --val "$P\webqsp_val.pkl" --emb-dir $E --out "$R\ret_webqsp_s42.pt" --labels gold --seed 42 --epochs 15 --patience 4
& $py retriever.py infer --pkl "$P\webqsp_test.pkl" --emb-dir $E --ckpt "$R\ret_webqsp_s42.pt" --out "$R\scores_webqsp_test_s42.pkl"
"##### [W3] assemble on WebQSP test #####"
& $py assemble.py --pkl "$P\webqsp_test.pkl" --scores "$R\scores_webqsp_test_s42.pkl" --ks 25 50 100 --out "$R\webqsp_results_s42.json" --save-sel "$R\sel_webqsp_s42.pkl" --strategies topk prim star scsa_oracle scsa_prior ecd nodepath --top-m 5 --k-sketch 5
"##### [W4] significance #####"
& $py significance.py --pkl "$P\webqsp_test.pkl" --sel "$R\sel_webqsp_s42.pkl" --k 50 --pairs scsa_prior:topk scsa_prior:star scsa_prior:scsa_oracle scsa_prior:nodepath
"##### [W5] reader on WebQSP (K=50) #####"
foreach ($st in @("topk", "scsa_prior")) {
  & $py reader.py --pkl "$P\webqsp_test.pkl" --sel "$R\sel_webqsp_s42.pkl" --strategy $st --k 50 --out "$R\reader_webqsp_${st}_50.json" --workers 6
}
"##### WEBQSP DONE #####"

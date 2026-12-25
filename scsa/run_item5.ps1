# Item 5: CWQ (RoG format) replication. Serial. Gold = shortest-path triples; oracle structure = proxy depths.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"; $pygte = "C:\Users\user\.conda\envs\gte\python.exe"
$env:HF_HUB_OFFLINE = "1"
$P = "D:\scsa_work\data\proc"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"; $C = "D:\scsa_work\data\cwq\data"
Set-Location "C:\Users\user\scsa"
"##### [5a] preprocess CWQ (test all; train first 6 shards ~9k; val 1 shard) #####"
if (-not (Test-Path "$P\cwq_test.pkl")) { & $py prep_webqsp.py --parquets (Get-ChildItem "$C\test-*.parquet" | ForEach-Object { $_.FullName }) --out "$P\cwq_test.pkl" --id-offset 400000 | Select-String "records=|mean edges" }
if (-not (Test-Path "$P\cwq_val.pkl")) { & $py prep_webqsp.py --parquets (Get-ChildItem "$C\validation-00000-*.parquet" | ForEach-Object { $_.FullName }) --out "$P\cwq_val.pkl" --id-offset 500000 | Select-String "records=|mean edges" }
foreach ($i in 0..5) {
  $o = "$P\shards\cwq_train_s{0:D2}.pkl" -f $i
  if (Test-Path $o) { continue }
  $f = (Get-ChildItem ("$C\train-{0:D5}-*.parquet" -f $i) | Select-Object -First 1).FullName
  & $py prep_webqsp.py --parquets $f --out $o --id-offset (600000 + 10000 * $i) | Select-String "records=|mean edges"
}
"##### [5b] gte embeddings #####"
& $pygte embed_cache.py --pkls "$P\cwq_test.pkl" "$P\cwq_val.pkl" --out-dir $E --model "D:\scsa_work\models\gte-large-en-v1.5" --backend hf --bs 256 | Select-String "new labels|done|Traceback"
foreach ($i in 0..5) { $o = "$P\shards\cwq_train_s{0:D2}.pkl" -f $i; & $pygte embed_cache.py --pkls $o --out-dir $E --model "D:\scsa_work\models\gte-large-en-v1.5" --backend hf --bs 256 | Select-String "new labels|done|Traceback" }
"##### [5c] train scorer on CWQ (shortest-path labels as SubgraphRAG) #####"
$train = ((0..5) | ForEach-Object { "$P\shards\cwq_train_s{0:D2}.pkl" -f $_ }) -join ","
if (-not (Test-Path "$R\ret_cwq_s42.pt")) { & $py retriever.py train --train $train --val "$P\cwq_val.pkl" --emb-dir $E --out "$R\ret_cwq_s42.pt" --labels gold --seed 42 --epochs 8 --patience 3 }
if (-not (Test-Path "$R\scores_cwq_test_s42.pkl")) { & $py retriever.py infer --pkl "$P\cwq_test.pkl" --emb-dir $E --ckpt "$R\ret_cwq_s42.pt" --out "$R\scores_cwq_test_s42.pkl" }
if (-not (Test-Path "$R\scores_cwq_val_s42.pkl")) { & $py retriever.py infer --pkl "$P\cwq_val.pkl" --emb-dir $E --ckpt "$R\ret_cwq_s42.pt" --out "$R\scores_cwq_val_s42.pkl" }
"##### [5d] validation tuning on CWQ val, then single test run #####"
& $py tune_decoding.py --pkl "$P\cwq_val.pkl" --scores "$R\scores_cwq_val_s42.pkl" --out "$R\tuning_cwq_val.json" --cfg-out "cfg_cwq_val.json" | Select-String "topk|best|cfg"
& $py assemble.py --pkl "$P\cwq_test.pkl" --scores "$R\scores_cwq_test_s42.pkl" --ks 25 50 100 --out "$R\cwq_results_s42.json" --save-sel "$R\sel_cwq_s42.pkl" --strategies topk prim star scsa_oracle scsa_prior ecd nodepath --top-m 5 --k-sketch 3 --uniform-depth 2 | Select-String "^== |K="
& $py significance.py --pkl "$P\cwq_test.pkl" --sel "$R\sel_cwq_s42.pkl" --k 50 --pairs scsa_prior:topk star:topk ecd:topk scsa_prior:scsa_oracle | Select-String "ALL"
"##### [5e] DeepSeek reader on CWQ (K=50): topk vs star vs ecd #####"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
foreach ($st in @("topk", "star", "ecd")) { if (-not (Test-Path "$R\reader_cwq_${st}_50.json")) { & $py reader.py --pkl "$P\cwq_test.pkl" --sel "$R\sel_cwq_s42.pkl" --strategy $st --k 50 --out "$R\reader_cwq_${st}_50.json" --workers 6 | Select-String "EM-Hits|tokens" } }
"##### ITEM 5 DONE #####"

# Item 3a/3b: G-Retriever official PCST; SubgraphRAG official Retriever class with its original shortest-path weak supervision.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$env:HF_HUB_OFFLINE = "1"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"
Set-Location "C:\Users\user\scsa"
"##### [3b] G-Retriever official PCST (default knobs and larger knobs) #####"
& $py baseline_gretriever.py --pkl "$P\test.pkl" --emb-dir $E --scores "$R\scores_full_gte_test_s42.pkl" --out "$R\sel_gret_k3.pkl" --topk 3 --topk-e 3 --cost-e 0.5 | Select-String "mean selected|^== |K="
& $py baseline_gretriever.py --pkl "$P\test.pkl" --emb-dir $E --scores "$R\scores_full_gte_test_s42.pkl" --out "$R\sel_gret_k20.pkl" --topk 20 --topk-e 20 --cost-e 0.5 | Select-String "mean selected|^== |K="
"##### [3a] SubgraphRAG official Retriever class, shortest-path labels, full data, seed 42 #####"
$train = ((0..2 + 5..21) | ForEach-Object { "$S\train_s{0:D2}.pkl" -f $_ }) -join ","
& $py retriever.py train --train $train --val "$P\val.pkl" --emb-dir $E --out "$R\ret_official_sp_s42.pt" --labels sp --seed 42 --epochs 8 --patience 3 --arch official
& $py retriever.py infer --pkl "$P\test.pkl" --emb-dir $E --ckpt "$R\ret_official_sp_s42.pt" --out "$R\scores_official_sp_test_s42.pkl"
& $py assemble.py --pkl "$P\test.pkl" --scores "$R\scores_official_sp_test_s42.pkl" --ks 25 50 100 --out "$R\official_sp_topk.json" --strategies topk | Select-String "^== |^topk"
"##### ITEM 3AB DONE #####"

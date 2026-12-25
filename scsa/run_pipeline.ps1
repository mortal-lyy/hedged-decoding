# Full pipeline after test embedding exists. Run from C:\Users\user\scsa
$ErrorActionPreference = "Continue"
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$env:HF_HUB_OFFLINE = "1"
$P = "D:\scsa_work\data\proc"; $E = "D:\scsa_work\data\emb"; $R = "D:\scsa_work\runs"
New-Item -ItemType Directory -Force $R | Out-Null
Set-Location "C:\Users\user\scsa"

"=== [1] embed train/val (incremental) ==="
& $py embed_cache.py --pkls "$P\train.pkl" "$P\val.pkl" --out-dir $E --model "D:\scsa_work\models\bge-large-en-v1.5" --bs 512

"=== [2] train retriever (gold labels, seed 42) ==="
& $py retriever.py train --train "$P\train.pkl" --val "$P\val.pkl" --emb-dir $E --out "$R\ret_gold_s42.pt" --labels gold --seed 42 --epochs 20 --patience 4

"=== [3] train retriever (shortest-path labels, seed 42) ==="
& $py retriever.py train --train "$P\train.pkl" --val "$P\val.pkl" --emb-dir $E --out "$R\ret_sp_s42.pt" --labels sp --seed 42 --epochs 20 --patience 4

"=== [4] infer test ==="
& $py retriever.py infer --pkl "$P\test.pkl" --emb-dir $E --ckpt "$R\ret_gold_s42.pt" --out "$R\scores_gold_s42.pkl"
& $py retriever.py infer --pkl "$P\test.pkl" --emb-dir $E --ckpt "$R\ret_sp_s42.pt" --out "$R\scores_sp_s42.pkl"

"=== [5] sketch predictor ==="
& $py sketch.py train --train "$P\train.pkl" --val "$P\val.pkl" --emb-dir $E --out "$R\sketch.pt" --epochs 15
& $py sketch.py predict --pkl "$P\test.pkl" --emb-dir $E --ckpt "$R\sketch.pt" --out "$R\sketch_test.pkl"

"=== [6] assemble + retrieval metrics ==="
& $py assemble.py --pkl "$P\test.pkl" --scores "$R\scores_gold_s42.pkl" --sketch "$R\sketch_test.pkl" --ks 25 50 100 200 --out "$R\results_gold_s42.json" --save-sel "$R\sel_gold_s42.pkl"
& $py assemble.py --pkl "$P\test.pkl" --scores "$R\scores_sp_s42.pkl" --sketch "$R\sketch_test.pkl" --ks 25 50 100 200 --out "$R\results_sp_s42.json" --save-sel "$R\sel_sp_s42.pkl"
"=== DONE ==="

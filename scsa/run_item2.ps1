# Item 2 serial chain: full GTSQA training data + gte-large encoder. ONE process at a time.
$ErrorActionPreference = "Continue"
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$pygte = "C:\Users\user\.conda\envs\gte\python.exe"
$env:HF_ENDPOINT = "https://hf-mirror.com"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"
New-Item -ItemType Directory -Force $S | Out-Null
Set-Location "C:\Users\user\scsa"

"##### [2a] download remaining shards #####"
& $py -I -c "from huggingface_hub import hf_hub_download
import os
for i in range(22):
    f = f'gtsqa-with-graphs/train-{i:05d}-of-00022.parquet'
    p = os.path.join(r'D:\scsa_work\data\GTSQA', f.replace('/', os.sep))
    if os.path.exists(p): continue
    hf_hub_download('Graphcore/GTSQA', f, repo_type='dataset', local_dir=r'D:\scsa_work\data\GTSQA'); print('ok', f, flush=True)
print('ALL SHARDS PRESENT')"

"##### [2b] preprocess shards (scorer train = shards 0-2 & 5-21; shard 3 = val source; shard 4 = reranker) #####"
foreach ($i in (0..2 + 5..21)) {
  $f = "D:\scsa_work\data\GTSQA\gtsqa-with-graphs\train-{0:D5}-of-00022.parquet" -f $i
  $o = "$S\train_s{0:D2}.pkl" -f $i
  if (Test-Path $o) { continue }
  "--- shard $i ---"
  & $py prep_gtsqa.py --parquets $f --out $o | Select-String "records=|saved"
}

"##### [2c] gte-large embeddings (one pkl group at a time) #####"
$env:HF_HUB_OFFLINE = "1"
& $pygte embed_cache.py --pkls "$P\test.pkl" "$P\val.pkl" "$P\rr_train.pkl" --out-dir $E --model "D:\scsa_work\models\gte-large-en-v1.5" --backend hf --bs 256
foreach ($i in (0..2 + 5..21)) {
  $o = "$S\train_s{0:D2}.pkl" -f $i
  "--- embed shard $i ---"
  & $pygte embed_cache.py --pkls $o --out-dir $E --model "D:\scsa_work\models\gte-large-en-v1.5" --backend hf --bs 256 | Select-String "new labels|done|Error|Traceback"
}

"##### [2d] train scorer on full data (streaming shards), gte encoder, 3 seeds #####"
$train = ((0..2 + 5..21) | ForEach-Object { "$S\train_s{0:D2}.pkl" -f $_ }) -join ","
foreach ($s in @(42, 43, 44)) {
  "--- seed $s ---"
  & $py retriever.py train --train $train --val "$P\val.pkl" --emb-dir $E --out "$R\ret_full_gte_s$s.pt" --labels gold --seed $s --epochs 8 --patience 3
  & $py retriever.py infer --pkl "$P\test.pkl" --emb-dir $E --ckpt "$R\ret_full_gte_s$s.pt" --out "$R\scores_full_gte_test_s$s.pkl"
  & $py retriever.py infer --pkl "$P\val.pkl" --emb-dir $E --ckpt "$R\ret_full_gte_s$s.pt" --out "$R\scores_full_gte_val_s$s.pkl"
  & $py retriever.py infer --pkl "$P\rr_train.pkl" --emb-dir $E --ckpt "$R\ret_full_gte_s$s.pt" --out "$R\scores_full_gte_rr_s$s.pkl"
}
"##### ITEM 2 CHAIN DONE #####"

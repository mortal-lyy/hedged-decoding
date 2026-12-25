# Item 8b (re-run; the original run_item8.ps1 reused $G as loop variable $g — PowerShell variables are case-insensitive).
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"; $pygte = "C:\Users\user\.conda\envs\gte\python.exe"
$env:HF_HUB_OFFLINE = "1"
$P = "D:\scsa_work\data\proc"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"; $GT = "D:\scsa_work\data\GTSQA\gtsqa-with-graphs"
Set-Location "C:\Users\user\scsa"
"##### [8b] more reranker data: GTSQA shard 3 rows 600+ (scorer-unseen; val = rows 0-599) #####"
if (-not (Test-Path "$P\rr_extra.pkl")) { & $py prep_gtsqa.py --parquets "$GT\train-00003-of-00022.parquet" --skip 600 --out "$P\rr_extra.pkl" | Select-String "records=|saved" }
& $pygte embed_cache.py --pkls "$P\rr_extra.pkl" --out-dir $E --model "D:\scsa_work\models\gte-large-en-v1.5" --backend hf --bs 256 | Select-String "new labels|done|Traceback"
foreach ($s in @(42, 43, 44)) {
  if (-not (Test-Path "$R\scores_full_gte_rrx_s$s.pkl")) { & $py retriever.py infer --pkl "$P\rr_extra.pkl" --emb-dir $E --ckpt "$R\ret_full_gte_s$s.pt" --out "$R\scores_full_gte_rrx_s$s.pkl" }
  if (-not (Test-Path "$R\feats2_rrx_s$s.pkl")) { & $py hyp_rerank.py build --pkl "$P\rr_extra.pkl" --scores "$R\scores_full_gte_rrx_s$s.pkl" --emb-dir $E --out "$R\feats2_rrx_s$s.pkl" | Select-String "questions" }
  & $py -c "import pickle; a=pickle.load(open(r'$R\feats2_rr_s$s.pkl','rb')); b=pickle.load(open(r'$R\feats2_rrx_s$s.pkl','rb')); a.update(b); pickle.dump(a, open(r'$R\feats2_rrbig_s$s.pkl','wb'), protocol=4); print('merged', len(a))"
  "=== seed $s reranker on 1400+extra questions ==="
  & $py hyp_rerank.py train --feats "$R\feats2_rrbig_s$s.pkl" --val-feats "$R\feats2_val_s$s.pkl" --out "$R\rr8_big_s$s.pt" --epochs 30 | Select-String "best"
  & $py hyp_rerank.py select --feats "$R\feats2_test_s$s.pkl" --pkl "$P\test.pkl" --ckpt "$R\rr8_big_s$s.pt" --scores "$R\scores_full_gte_test_s$s.pkl" --tau 0.25 --ks 25 50 100 --out "$R\sel8_big_s$s.pkl" | Select-String "candidate recall|^== |K="
}
"##### ITEM 8b DONE #####"

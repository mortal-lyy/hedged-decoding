# Item 2 completion: rebuild reranker on strong (full-data, gte) scorer; tune on val; single test run, 3 seeds. Serial.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"
Set-Location "C:\Users\user\scsa"
foreach ($s in @(42, 43, 44)) {
  "##### seed ${s}: hypothesis features #####"
  & $py hyp_rerank.py build --pkl "$P\rr_train.pkl" --scores "$R\scores_full_gte_rr_s$s.pkl" --emb-dir $E --out "$R\feats2_rr_s$s.pkl" | Select-String "questions"
  & $py hyp_rerank.py build --pkl "$P\val.pkl" --scores "$R\scores_full_gte_val_s$s.pkl" --emb-dir $E --out "$R\feats2_val_s$s.pkl" | Select-String "questions"
  & $py hyp_rerank.py build --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s$s.pkl" --emb-dir $E --out "$R\feats2_test_s$s.pkl" | Select-String "questions"
  "##### seed ${s}: train reranker #####"
  & $py hyp_rerank.py train --feats "$R\feats2_rr_s$s.pkl" --val-feats "$R\feats2_val_s$s.pkl" --out "$R\rerank2_s$s.pt" --epochs 30 | Select-String "epoch (0|9|19|29) |best"
}
"##### validation tuning (seed 42) #####"
& $py tune_decoding.py --pkl "$P\val.pkl" --scores "$R\scores_full_gte_val_s42.pkl" --feats "$R\feats2_val_s42.pkl" --ckpt "$R\rerank2_s42.pt" --out "$R\tuning2_val_s42.json" --cfg-out "cfg2_val.json" | Select-String "topk|best|cfg"
foreach ($s in @(42, 43, 44)) {
  "##### seed ${s}: final test evaluation (val-chosen cfg) #####"
  & $py final_eval.py --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s$s.pkl" --feats "$R\feats2_test_s$s.pkl" --ckpt "$R\rerank2_s$s.pt" --cfg cfg2_val.json --out-prefix "$R\final2_s$s" | Select-String "^K="
}
"##### ITEM 2 DONE #####"


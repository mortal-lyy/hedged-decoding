# Item 9: decoder-aware (structured) training of the triple scorer. Serial.
#  9a score all training shards with the seed-42 scorer; 9b mine hard negatives = non-gold triples the hedged decoder selects;
#  9c fine-tune with up-weighted hard negatives / positives (checkpoint chosen by val hedged-decoder recall) + control
#     fine-tune with identical schedule but plain BCE; 9d val tuning -> single test run for both; 9e per-structure breakdown.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"; $H = "$R\hn"
New-Item -ItemType Directory -Force $H | Out-Null
Set-Location "C:\Users\user\scsa"
$ids = (0..2) + (5..21)
"##### [9a] scorer scores on training shards #####"
foreach ($i in $ids) {
  $sh = "$S\train_s{0:D2}.pkl" -f $i; $o = "$H\scores_train_s{0:D2}.pkl" -f $i
  if (-not (Test-Path $o)) { & $py retriever.py infer --pkl $sh --emb-dir $E --ckpt "$R\ret_full_gte_s42.pt" --out $o | Select-String "saved" }
}
"##### [9b] mine decoder hard negatives (uniform depth-2 star, m=3, budget 60) #####"
foreach ($i in $ids) {
  $sh = "$S\train_s{0:D2}.pkl" -f $i; $sc = "$H\scores_train_s{0:D2}.pkl" -f $i; $o = "$H\hn_train_s{0:D2}.pkl" -f $i
  if (-not (Test-Path $o)) { & $py mine_hardneg.py --pkl $sh --scores $sc --out $o --m 3 --depth 2 --budget 60 }
}
"##### [9c] fine-tune: structured (hard-negative reweighting) vs control (same schedule, plain BCE) #####"
$train = ($ids | ForEach-Object { "$S\train_s{0:D2}.pkl" -f $_ }) -join ","
if (-not (Test-Path "$R\ret_hn_s42.pt")) { & $py retriever.py train --train $train --val "$P\val.pkl" --emb-dir $E --out "$R\ret_hn_s42.pt" --labels gold --seed 42 --epochs 3 --patience 3 --lr 3e-4 --init "$R\ret_full_gte_s42.pt" --hardneg-dir $H --hardneg-weight 5 --pos-weight 3 --val-metric star }
if (-not (Test-Path "$R\ret_ctrl_s42.pt")) { & $py retriever.py train --train $train --val "$P\val.pkl" --emb-dir $E --out "$R\ret_ctrl_s42.pt" --labels gold --seed 42 --epochs 3 --patience 3 --lr 3e-4 --init "$R\ret_full_gte_s42.pt" --val-metric star }
"##### [9d] infer, validation tuning, single test run (both variants) #####"
foreach ($v in @("hn", "ctrl")) {
  foreach ($sp in @("val", "test", "rr")) {
    $pk = if ($sp -eq "rr") { "$P\rr_train.pkl" } else { "$P\$sp.pkl" }
    if (-not (Test-Path "$R\scores_${v}_${sp}_s42.pkl")) { & $py retriever.py infer --pkl $pk --emb-dir $E --ckpt "$R\ret_${v}_s42.pt" --out "$R\scores_${v}_${sp}_s42.pkl" | Select-String "saved" }
    if (-not (Test-Path "$R\feats_${v}_${sp}_s42.pkl")) { & $py hyp_rerank.py build --pkl $pk --scores "$R\scores_${v}_${sp}_s42.pkl" --emb-dir $E --out "$R\feats_${v}_${sp}_s42.pkl" | Select-String "questions" }
  }
  & $py hyp_rerank.py train --feats "$R\feats_${v}_rr_s42.pkl" --val-feats "$R\feats_${v}_val_s42.pkl" --out "$R\rerank_${v}_s42.pt" --epochs 30 | Select-String "best"
  & $py tune_decoding.py --pkl "$P\val.pkl" --scores "$R\scores_${v}_val_s42.pkl" --feats "$R\feats_${v}_val_s42.pkl" --ckpt "$R\rerank_${v}_s42.pt" --out "$R\tuning_${v}_val_s42.json" --cfg-out "cfg_${v}_val.json" | Select-String "topk|best|cfg"
  "=== final test run: $v ==="
  & $py final_eval.py --pkl "$P\test.pkl" --scores "$R\scores_${v}_test_s42.pkl" --feats "$R\feats_${v}_test_s42.pkl" --ckpt "$R\rerank_${v}_s42.pt" --cfg "cfg_${v}_val.json" --out-prefix "$R\final_${v}_s42" | Select-String "^K="
}
"##### [9e] per-structure breakdown: base (item 2) vs ctrl vs hn #####"
& $py structure_breakdown.py --pkl "$P\test.pkl" --sels "base=$R\final2_s42_sel.pkl" "ctrl=$R\final_ctrl_s42_sel.pkl" "hn=$R\final_hn_s42_sel.pkl" --ks 50 100
"##### ITEM 9 DONE #####"

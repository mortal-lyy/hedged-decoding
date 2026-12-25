# Group C: cross-dataset.  C1 CWQ: shard scores (CWQ scorer), chain mining, ranker (1 epoch, lambda 0.01), hybrid decoding (m chosen on cwq_val grid), 3 seeds.
# C2 WebQSP: GTSQA seed-42 ranker zero-shot -> hybrid decoding.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"; $C = "$R\chains"; $RK = "$R\rank"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
foreach ($sd in @(42, 43, 44)) {
  "##### [C1] CWQ seed ${sd}: shard scores + chains #####"
  New-Item -ItemType Directory -Force "$C\cwq_s$sd" | Out-Null
  foreach ($i in (0..5)) {
    $sh = "$S\cwq_train_s{0:D2}.pkl" -f $i; $sc = "$R\hn\scores_cwq_train_s{0:D2}_s$sd.pkl" -f $i; $o = "$C\cwq_s$sd\chains_cwq_train_s{0:D2}.pkl" -f $i
    if (-not (Test-Path $sc)) { & $py retriever.py infer --pkl $sh --emb-dir $E --ckpt "$R\ret_cwq_s$sd.pt" --out $sc | Select-String "saved" }
    if (-not (Test-Path $o)) { & $py pathtrain_chains.py --pkl $sh --scores $sc --out $o --workers 6 | Select-String "questions" }
  }
  "##### [C1] CWQ seed ${sd}: ranker #####"
  $train = ((0..5) | ForEach-Object { "$S\cwq_train_s{0:D2}.pkl" -f $_ }) -join ","
  if (-not (Test-Path "$R\ret_chain_cwq_s$sd.pt")) { & $py retriever.py train --train $train --val "$P\cwq_val.pkl" --emb-dir $E --out "$R\ret_chain_cwq_s$sd.pt" --labels gold --seed $sd --epochs 1 --patience 1 --lr 1e-4 --init "$R\ret_cwq_s$sd.pt" --chain-dir "$C\cwq_s$sd" --chain-weight 0.01 --chain-loss listwise --val-metric star50 }
  foreach ($sp in @("cwq_test", "cwq_val")) {
    if (-not (Test-Path "$RK\rank_${sp}_s$sd.pkl")) { & $py retriever.py infer --pkl "$P\$sp.pkl" --emb-dir $E --ckpt "$R\ret_chain_cwq_s$sd.pt" --out "$RK\rank_${sp}_s$sd.pkl" | Select-String "saved" }
  }
  "##### [C1] CWQ seed ${sd}: m selection on cwq_val, hybrid on test #####"
  & $py pathtrain_hybrid2.py --pkl "$P\cwq_val.pkl" --base "$R\scores_cwq_val_s$sd.pkl" --rankers "chain=$RK\rank_cwq_val_s$sd.pkl" --grid --out "$R\c1_hybrid_cwqval_s$sd.json" --workers 6 | Select-String "chain\|"
  $ms = & $py -c "import json; d=json.load(open(r'$R\c1_hybrid_cwqval_s$sd.json')); out={}; [out.__setitem__(K, max((3,5,10,20), key=lambda m: d[f'chain|{m}|1.0|ALL'][str(K)])) for K in (25,50,100)]; print(' '.join(str(out[K]) for K in (25,50,100)))"
  "cwq seed $sd chosen m (K=25/50/100): $ms"
  $mlist = $ms.Split(" ") | Select-Object -Unique
  foreach ($m in $mlist) {
    & $py pathtrain_hybrid2.py --pkl "$P\cwq_test.pkl" --base "$R\scores_cwq_test_s$sd.pkl" --rankers "chain=$RK\rank_cwq_test_s$sd.pkl" --cfg "$m,1.0" --out "$R\c1_hybrid_cwq_m${m}_s$sd.json" --sel "$R\sel_hyb_cwq_m${m}_s$sd.pkl" --ref-sel "$R\final_cwq_s${sd}_sel.pkl" --ref-vhd "$R\sel_vhd_cwq_s$sd.pkl" --workers 6 | Select-String "== ALL|  chain"
  }
}
"##### [C2] WebQSP: GTSQA seed-42 ranker zero-shot #####"
if (-not (Test-Path "$RK\rank_webqsp_test_s42.pkl")) { & $py retriever.py infer --pkl "$P\webqsp_test.pkl" --emb-dir $E --ckpt "$R\ret_chain_s42.pt" --out "$RK\rank_webqsp_test_s42.pkl" | Select-String "saved" }
foreach ($m in @(10, 20)) {
  & $py pathtrain_hybrid2.py --pkl "$P\webqsp_test.pkl" --base "$R\scores_webqsp_test_s42.pkl" --rankers "chain=$RK\rank_webqsp_test_s42.pkl" --cfg "$m,1.0" --out "$R\c2_hybrid_webqsp_m${m}_s42.json" --sel "$R\sel_hyb_webqsp_m${m}_s42.pkl" --ref-sel "$R\sel_webqsp_s42.pkl" --ref-vhd "$R\sel_vhd_webqsp_s42.pkl" --workers 6 | Select-String "== ALL|  chain"
}
"##### C DONE #####"

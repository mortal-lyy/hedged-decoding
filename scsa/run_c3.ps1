# C3: learned weights + ranker posterior on CWQ, 3 seeds. Ranker scores on CWQ shards / val / test, union features, fixed cfg from the
# cwq_val grid, training (model selection on cwq_val), selection on cwq_test vs Star/ECD/VHD.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"; $RK = "$R\rank"; $G = "$L\grid"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
foreach ($sd in @(42, 43, 44)) {
  "##### [C3] CWQ seed ${sd}: ranker scores on shards #####"
  foreach ($i in (0..5)) {
    $sh = "$S\cwq_train_s{0:D2}.pkl" -f $i; $o = "$RK\rank_cwq_train_s{0:D2}_s$sd.pkl" -f $i
    if (-not (Test-Path $o)) { & $py retriever.py infer --pkl $sh --emb-dir $E --ckpt "$R\ret_chain_cwq_s$sd.pt" --out $o | Select-String saved }
  }
  "##### [C3] CWQ seed ${sd}: features + val grid #####"
  foreach ($i in (0..5)) {
    $sh = "$S\cwq_train_s{0:D2}.pkl" -f $i; $sc = "$R\hn\scores_cwq_train_s{0:D2}_s$sd.pkl" -f $i; $rs = "$RK\rank_cwq_train_s{0:D2}_s$sd.pkl" -f $i; $o = "$L\featsU_cwq_train_s{0:D2}_s$sd.pkl" -f $i
    if (-not (Test-Path $o)) { & $py lhd_build.py --pkl $sh --scores $sc --rank-scores $rs --out $o --workers 5 | Select-String questions }
  }
  foreach ($sp in @("cwq_val", "cwq_test")) {
    if (-not (Test-Path "$L\featsU_${sp}_s$sd.pkl")) { & $py lhd_build.py --pkl "$P\$sp.pkl" --scores "$R\scores_${sp}_s$sd.pkl" --rank-scores "$RK\rank_${sp}_s$sd.pkl" --out "$L\featsU_${sp}_s$sd.pkl" --workers 5 | Select-String questions }
  }
  if (-not (Test-Path "$G\grid_cwq_val_s$sd.json")) { & $py lhd_oracle.py --pkl "$P\cwq_val.pkl" --scores "$R\scores_cwq_val_s$sd.pkl" --out "$G\grid_cwq_val_s$sd.json" --workers 5 | Select-String "K= 50 ALL" }
  $fixed = "$L\fixed_cfg_cwq_s$sd.json"
  & $py -c "import json,numpy as np; g=json.load(open(r'$G\grid_cwq_val_s$sd.json'))['per_question']; cf=sorted({k.rsplit('|',1)[0] for k in next(iter(g.values()))['grid']}); out={str(K): max(cf, key=lambda c: np.mean([q['grid'][c+'|'+str(K)] for q in g.values()])) for K in (25,50,100)}; json.dump(out, open(r'$fixed','w')); print('cwq fixed cfg', out)"
  "##### [C3] CWQ seed ${sd}: training + selection #####"
  $feats = ((0..5) | ForEach-Object { "$L\featsU_cwq_train_s{0:D2}_s$sd.pkl" -f $_ }) -join ","
  if (-not (Test-Path "$L\lhdU_cwq_s$sd.pt")) { & $py lhd_train.py train --feats $feats --val-feats "$L\featsU_cwq_val_s$sd.pkl" --val-pkl "$P\cwq_val.pkl" --val-scores "$R\scores_cwq_val_s$sd.pkl" --out "$L\lhdU_cwq_s$sd.pt" --epochs 6 --eps 0.01 --objective recall }
  & $py lhd_train.py select --feats "$L\featsU_cwq_test_s$sd.pkl" --pkl "$P\cwq_test.pkl" --scores "$R\scores_cwq_test_s$sd.pkl" --ckpt "$L\lhdU_cwq_s$sd.pt" --out "$L\sel_lhdU_cwq_s$sd.pkl" --ref-sel "$R\final_cwq_s${sd}_sel.pkl" --ref-vhd "$R\sel_vhd_cwq_s$sd.pkl" --fixed-cfg $fixed --metrics "$L\metrics_lhdU_cwq_s$sd.json" | Select-String "^K= *(25|50|100) ALL|^class"
}
"##### C3 DONE #####"

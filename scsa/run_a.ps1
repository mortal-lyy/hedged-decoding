# Group A: learned weights + ranker posterior.  A1 ranker scores on shards/held-out; A2 features with ranker posterior; A3 training + selection (3 seeds).
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"; $RK = "$R\rank"
New-Item -ItemType Directory -Force $RK | Out-Null
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
$ids = (0..2) + (5..21)
foreach ($sd in @(42, 43, 44)) {
  "##### [A1] seed ${sd}: ranker scores #####"
  foreach ($i in $ids) {
    $sh = "$S\train_s{0:D2}.pkl" -f $i; $o = "$RK\rank_train_s{0:D2}_s$sd.pkl" -f $i
    if (-not (Test-Path $o)) { & $py retriever.py infer --pkl $sh --emb-dir $E --ckpt "$R\ret_chain_s$sd.pt" --out $o | Select-String "saved" }
  }
  foreach ($pair in @(@("rr_train", "rr"), @("rr_extra", "rrx"), @("val", "val"), @("hardval", "hardval"), @("test", "test"))) {
    $pk = $pair[0]; $tag = $pair[1]
    if (-not (Test-Path "$RK\rank_${tag}_s$sd.pkl")) { & $py retriever.py infer --pkl "$P\$pk.pkl" --emb-dir $E --ckpt "$R\ret_chain_s$sd.pt" --out "$RK\rank_${tag}_s$sd.pkl" | Select-String "saved" }
  }
  "##### [A2] seed ${sd}: features with ranker posterior #####"
  $hn = if ($sd -eq 42) { "$R\hn\scores_train_s{0:D2}.pkl" } else { "$R\hn\scores_train_s{0:D2}_s$sd.pkl" }
  foreach ($i in $ids) {
    $sh = "$S\train_s{0:D2}.pkl" -f $i; $sc = $hn -f $i; $rs = "$RK\rank_train_s{0:D2}_s$sd.pkl" -f $i; $o = "$L\featsR_train_s{0:D2}_s$sd.pkl" -f $i
    if (-not (Test-Path $o)) { & $py lhd_build.py --pkl $sh --scores $sc --rank-scores $rs --out $o --workers 6 | Select-String "questions" }
  }
  $base = @{rr = "$R\scores_full_gte_rr_s$sd.pkl"; rrx = "$R\scores_full_gte_rrx_s$sd.pkl"; val = "$R\scores_full_gte_val_s$sd.pkl"; hardval = "$R\scores_hardval_s$sd.pkl"; test = "$R\scores_full_gte_test_s$sd.pkl"}
  foreach ($pair in @(@("rr_train", "rr"), @("rr_extra", "rrx"), @("val", "val"), @("hardval", "hardval"), @("test", "test"))) {
    $pk = $pair[0]; $tag = $pair[1]
    if (-not (Test-Path "$L\featsR_${tag}_s$sd.pkl")) { & $py lhd_build.py --pkl "$P\$pk.pkl" --scores $base[$tag] --rank-scores "$RK\rank_${tag}_s$sd.pkl" --out "$L\featsR_${tag}_s$sd.pkl" --workers 6 | Select-String "questions" }
  }
  & $py -c "import pickle,json; ids=set(int(i) for i in json.load(open(r'$P\hardval_ids.json'))); d={}; [d.update(pickle.load(open(p,'rb'))) for p in (r'$L\featsR_rr_s$sd.pkl', r'$L\featsR_rrx_s$sd.pkl', r'$L\featsR_val_s$sd.pkl')]; d={k:v for k,v in d.items() if int(k) not in ids}; pickle.dump(d, open(r'$L\featsR_heldout_s$sd.pkl','wb'), protocol=4); print('held-out feats', len(d))"
  "##### [A3] seed ${sd}: training + selection #####"
  $feats = (($ids | ForEach-Object { "$L\featsR_train_s{0:D2}_s$sd.pkl" -f $_ }) + @("$L\featsR_heldout_s$sd.pkl")) -join ","
  $hv = "$L\featsR_hardval_s$sd.pkl"; $te = "$L\featsR_test_s$sd.pkl"; $fixed = "$L\fixed_cfg_s$sd.json"
  if (-not (Test-Path "$L\lhdR_s$sd.pt")) { & $py lhd_train.py train --feats $feats --val-feats $hv --val-pkl "$P\hardval.pkl" --val-scores "$R\scores_hardval_s$sd.pkl" --out "$L\lhdR_s$sd.pt" --epochs 6 --eps 0.01 --objective recall }
  & $py lhd_train.py select --feats $te --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s$sd.pkl" --ckpt "$L\lhdR_s$sd.pt" --out "$L\sel_lhdR_s$sd.pkl" --ref-sel "$R\final2_s${sd}_sel.pkl" --ref-vhd "$R\sel_vhd_s$sd.pkl" --fixed-cfg $fixed --metrics "$L\metrics_lhdR_s$sd.json"
}
"##### A DONE #####"

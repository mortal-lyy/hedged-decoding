# Group A' : hypothesis set = base top-20 UNION ranker top-20 (featsU); learned weights with ranker posterior features; 3 seeds.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"; $RK = "$R\rank"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
$ids = (0..2) + (5..21)
foreach ($sd in @(42, 43, 44)) {
  "##### [A2'] seed ${sd}: union features #####"
  $hn = if ($sd -eq 42) { "$R\hn\scores_train_s{0:D2}.pkl" } else { "$R\hn\scores_train_s{0:D2}_s$sd.pkl" }
  foreach ($i in $ids) {
    $sh = "$S\train_s{0:D2}.pkl" -f $i; $sc = $hn -f $i; $rs = "$RK\rank_train_s{0:D2}_s$sd.pkl" -f $i; $o = "$L\featsU_train_s{0:D2}_s$sd.pkl" -f $i
    if (-not (Test-Path $o)) { & $py lhd_build.py --pkl $sh --scores $sc --rank-scores $rs --out $o --workers 6 | Select-String "questions" }
  }
  $base = @{rr = "$R\scores_full_gte_rr_s$sd.pkl"; rrx = "$R\scores_full_gte_rrx_s$sd.pkl"; val = "$R\scores_full_gte_val_s$sd.pkl"; hardval = "$R\scores_hardval_s$sd.pkl"; test = "$R\scores_full_gte_test_s$sd.pkl"}
  foreach ($pair in @(@("rr_train", "rr"), @("rr_extra", "rrx"), @("val", "val"), @("hardval", "hardval"), @("test", "test"))) {
    $pk = $pair[0]; $tag = $pair[1]
    if (-not (Test-Path "$L\featsU_${tag}_s$sd.pkl")) { & $py lhd_build.py --pkl "$P\$pk.pkl" --scores $base[$tag] --rank-scores "$RK\rank_${tag}_s$sd.pkl" --out "$L\featsU_${tag}_s$sd.pkl" --workers 6 | Select-String "questions" }
  }
  & $py -c "import pickle,json; ids=set(int(i) for i in json.load(open(r'$P\hardval_ids.json'))); d={}; [d.update(pickle.load(open(p,'rb'))) for p in (r'$L\featsU_rr_s$sd.pkl', r'$L\featsU_rrx_s$sd.pkl', r'$L\featsU_val_s$sd.pkl')]; d={k:v for k,v in d.items() if int(k) not in ids}; pickle.dump(d, open(r'$L\featsU_heldout_s$sd.pkl','wb'), protocol=4); print('held-out feats', len(d))"
  "##### [A3'] seed ${sd}: training + selection #####"
  $feats = (($ids | ForEach-Object { "$L\featsU_train_s{0:D2}_s$sd.pkl" -f $_ }) + @("$L\featsU_heldout_s$sd.pkl")) -join ","
  $hv = "$L\featsU_hardval_s$sd.pkl"; $te = "$L\featsU_test_s$sd.pkl"; $fixed = "$L\fixed_cfg_s$sd.json"
  if (-not (Test-Path "$L\lhdU_s$sd.pt")) { & $py lhd_train.py train --feats $feats --val-feats $hv --val-pkl "$P\hardval.pkl" --val-scores "$R\scores_hardval_s$sd.pkl" --out "$L\lhdU_s$sd.pt" --epochs 6 --eps 0.01 --objective recall }
  & $py lhd_train.py select --feats $te --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s$sd.pkl" --ckpt "$L\lhdU_s$sd.pt" --out "$L\sel_lhdU_s$sd.pkl" --ref-sel "$R\final2_s${sd}_sel.pkl" --ref-vhd "$R\sel_vhd_s$sd.pkl" --fixed-cfg $fixed --metrics "$L\metrics_lhdU_s$sd.json"
}
"##### A' DONE #####"

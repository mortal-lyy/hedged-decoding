# E13s: seeds 43/44 for LHD (weight network E2 config + configuration policy P1): shard scoring, features, grids, training, selection.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"; $G = "$L\grid"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
while (-not ((Select-String -Path "D:\scsa_work\e12c_log.txt" -Pattern "E12c DONE" -Quiet) -and (Select-String -Path "D:\scsa_work\e12d_log.txt" -Pattern "E12d DONE" -Quiet))) { Start-Sleep -Seconds 60 }
$ids = (0..2) + (5..21)
foreach ($sd in @(43, 44)) {
  "##### [E13s] seed ${sd}: shard scores #####"
  foreach ($i in $ids) {
    $sh = "$S\train_s{0:D2}.pkl" -f $i; $o = "$R\hn\scores_train_s{0:D2}_s$sd.pkl" -f $i
    if (-not (Test-Path $o)) { & $py retriever.py infer --pkl $sh --emb-dir $E --ckpt "$R\ret_full_gte_s$sd.pt" --out $o | Select-String "saved" }
  }
  foreach ($sp in @("hardval", "rr_train", "rr_extra")) {
    $tag = @{hardval = "hardval"; rr_train = "rr"; rr_extra = "rrx"}[$sp]
    if (-not (Test-Path "$R\scores_${tag}_s$sd.pkl")) { & $py retriever.py infer --pkl "$P\$sp.pkl" --emb-dir $E --ckpt "$R\ret_full_gte_s$sd.pt" --out "$R\scores_${tag}_s$sd.pkl" | Select-String "saved" }
  }
  "##### [E13s] seed ${sd}: features + grids #####"
  foreach ($i in $ids) {
    $sh = "$S\train_s{0:D2}.pkl" -f $i; $sc = "$R\hn\scores_train_s{0:D2}_s$sd.pkl" -f $i
    $o = "$L\feats_train_s{0:D2}_s$sd.pkl" -f $i; $gfile = "$G\grid_train_s{0:D2}_s$sd.json" -f $i
    if (-not (Test-Path $o)) { & $py lhd_build.py --pkl $sh --scores $sc --out $o --workers 6 | Select-String "questions" }
    if (-not (Test-Path $gfile)) { & $py lhd_oracle.py --pkl $sh --scores $sc --out $gfile --workers 6 | Select-String "K= 50 ALL" }
  }
  foreach ($pair in @(@("hardval", "$R\scores_hardval_s$sd.pkl", "hardval"), @("test", "$R\scores_full_gte_test_s$sd.pkl", "test"), @("val", "$R\scores_full_gte_val_s$sd.pkl", "val"), @("rr_train", "$R\scores_rr_s$sd.pkl", "rr"), @("rr_extra", "$R\scores_rrx_s$sd.pkl", "rrx"))) {
    $pk = $pair[0]; $sc = $pair[1]; $tag = $pair[2]
    if (-not (Test-Path "$L\feats_${tag}_s$sd.pkl")) { & $py lhd_build.py --pkl "$P\$pk.pkl" --scores $sc --out "$L\feats_${tag}_s$sd.pkl" --workers 6 | Select-String "questions" }
    if (-not (Test-Path "$G\grid_${tag}_s$sd.json")) { & $py lhd_oracle.py --pkl "$P\$pk.pkl" --scores $sc --out "$G\grid_${tag}_s$sd.json" --workers 6 | Select-String "K= 50 ALL" }
  }
  & $py -c "import pickle,json; ids=set(int(i) for i in json.load(open(r'$P\hardval_ids.json'))); d={}; [d.update(pickle.load(open(p,'rb'))) for p in (r'$L\feats_rr_s$sd.pkl', r'$L\feats_rrx_s$sd.pkl', r'$L\feats_val_s$sd.pkl')]; d={k:v for k,v in d.items() if int(k) not in ids}; pickle.dump(d, open(r'$L\feats_heldout_s$sd.pkl','wb'), protocol=4); print('held-out feats', len(d))"
  $feats = (($ids | ForEach-Object { "$L\feats_train_s{0:D2}_s$sd.pkl" -f $_ }) + @("$L\feats_heldout_s$sd.pkl")) -join ","
  $grids = (($ids | ForEach-Object { "$G\grid_train_s{0:D2}_s$sd.json" -f $_ }) + @("$G\grid_rr_s$sd.json", "$G\grid_rrx_s$sd.json", "$G\grid_val_s$sd.json")) -join ","
  $hv = "$L\feats_hardval_s$sd.pkl"; $hvg = "$G\grid_hardval_s$sd.json"; $te = "$L\feats_test_s$sd.pkl"; $teg = "$G\grid_test_s$sd.json"
  # fixed configuration per K chosen on this seed's hard-val grid (written to a JSON file; select accepts a path)
  $fixed = "$L\fixed_cfg_s$sd.json"
  & $py -c "import json,numpy as np; g=json.load(open(r'$hvg'))['per_question']; cf=sorted({k.rsplit('|',1)[0] for k in next(iter(g.values()))['grid']}); out={str(K): max(cf, key=lambda c: np.mean([q['grid'][c+'|'+str(K)] for q in g.values()])) for K in (25,50,100)}; json.dump(out, open(r'$fixed','w')); print('fixed cfg', out)"
  "##### [E13s] seed ${sd}: training #####"
  if (-not (Test-Path "$L\lhd_e2_s$sd.pt")) { & $py lhd_train.py train --feats $feats --val-feats $hv --val-pkl "$P\hardval.pkl" --val-scores "$R\scores_hardval_s$sd.pkl" --out "$L\lhd_e2_s$sd.pt" --epochs 6 --eps 0.01 --objective recall }
  if (-not (Test-Path "$L\pol_p1_s$sd.pt")) { & $py lhd_policy.py train --grid $grids --feats $feats --val-grid $hvg --val-feats $hv --out "$L\pol_p1_s$sd.pt" --epochs 60 }
  "##### [E13s] seed ${sd}: selection #####"
  & $py lhd_train.py select --feats $te --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s$sd.pkl" --ckpt "$L\lhd_e2_s$sd.pt" --out "$L\sel_lhd_e2_s$sd.pkl" --ref-sel "$R\final2_s${sd}_sel.pkl" --ref-vhd "$R\sel_vhd_s$sd.pkl" --fixed-cfg $fixed --metrics "$L\metrics_lhd_e2_s$sd.json"
  & $py lhd_policy.py select --grid $teg --feats $te --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s$sd.pkl" --ckpt "$L\pol_p1_s$sd.pt" --out "$L\sel_pol_p1_s$sd.pkl" --ref-sel "$R\final2_s${sd}_sel.pkl" --ref-vhd "$R\sel_vhd_s$sd.pkl" --fixed-cfg $fixed --metrics "$L\metrics_pol_p1_s$sd.json"
}
"##### E13s DONE #####"




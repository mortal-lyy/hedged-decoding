# E13b: LHD weight network with hypothesis inclusion (eps = 0.01 of max weight), trained on hard training questions of the
# shards + held-out questions (rr_train, rr_extra, val minus hard-val); ablations: no hard-only, triple objective, HHR label
# objective, no inclusion. Selection on test with the fixed-configuration baseline chosen on hard-val.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $R = "D:\scsa_work\runs"; $H = "$R\hn"; $L = "$R\lhd"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
"##### [E13b] features on held-out questions (base seed-42 scores) #####"
if (-not (Test-Path "$L\feats_rr_s42.pkl")) { & $py lhd_build.py --pkl "$P\rr_train.pkl" --scores "$R\scores_full_gte_rr_s42.pkl" --out "$L\feats_rr_s42.pkl" --workers 6 | Select-String "questions" }
if (-not (Test-Path "$L\feats_rrx_s42.pkl")) { & $py lhd_build.py --pkl "$P\rr_extra.pkl" --scores "$R\scores_full_gte_rrx_s42.pkl" --out "$L\feats_rrx_s42.pkl" --workers 6 | Select-String "questions" }
while (-not (Test-Path "$L\feats_val_s42.pkl")) { Start-Sleep -Seconds 30 }
& $py -c "import pickle,json; ids=set(int(i) for i in json.load(open(r'$P\hardval_ids.json'))); d={}; [d.update(pickle.load(open(p,'rb'))) for p in (r'$L\feats_rr_s42.pkl', r'$L\feats_rrx_s42.pkl', r'$L\feats_val_s42.pkl')]; n0=len(d); d={k:v for k,v in d.items() if int(k) not in ids}; pickle.dump(d, open(r'$L\feats_heldout_s42.pkl','wb'), protocol=4); print('held-out feats', n0, '->', len(d), 'after removing hard-val')"
$feats = (((0..2) + (5..21)) | ForEach-Object { "$L\feats_train_s{0:D2}_s42.pkl" -f $_ }) -join ","
$shpk = (((0..2) + (5..21)) | ForEach-Object { "$S\train_s{0:D2}.pkl" -f $_ }) -join ","
$shsc = (((0..2) + (5..21)) | ForEach-Object { "$H\scores_train_s{0:D2}.pkl" -f $_ }) -join ","
$hopk = "$P\rr_train.pkl,$P\rr_extra.pkl,$P\val.pkl"; $hosc = "$R\scores_full_gte_rr_s42.pkl,$R\scores_full_gte_rrx_s42.pkl,$R\scores_full_gte_val_s42.pkl"
$hv = "$R\lhd_feats_hardval_s42.pkl"; $te = "$R\lhd_feats_test_s42.pkl"
$V = @("--val-feats", $hv, "--val-pkl", "$P\hardval.pkl", "--val-scores", "$R\scores_hardval_s42.pkl")
$HO = @("--hard-only", "--train-pkls", "$shpk,$hopk", "--train-scores", "$shsc,$hosc")
$fixed = '{\"25\":\"u3|10|0.3\",\"50\":\"u3|20|0.3\",\"100\":\"6|10|0.3\"}'
"##### [E13b] training #####"
"=== E1: eps 0.01, recall objective, temperature, hard-only shards + held-out ==="
& $py lhd_train.py train --feats "$feats,$L\feats_heldout_s42.pkl" @V --out "$L\lhd_e1_s42.pt" --epochs 12 --eps 0.01 --objective recall @HO
"=== E2: eps 0.01, recall objective, all questions (no hard-only) ==="
& $py lhd_train.py train --feats "$feats,$L\feats_heldout_s42.pkl" @V --out "$L\lhd_e2_s42.pt" --epochs 6 --eps 0.01 --objective recall
"=== E3: eps 0.01, triple-listwise objective (beta 0.5), hard-only ==="
& $py lhd_train.py train --feats "$feats,$L\feats_heldout_s42.pkl" @V --out "$L\lhd_e3_s42.pt" --epochs 12 --eps 0.01 --objective triple --beta 0.5 @HO
"=== E4: eps 0.01, answer-label listwise objective (HHR), hard-only ==="
& $py lhd_train.py train --feats "$feats,$L\feats_heldout_s42.pkl" @V --out "$L\lhd_e4_s42.pt" --epochs 12 --eps 0.01 --objective label @HO
"=== E5: no inclusion (eps 0), recall objective, hard-only ==="
& $py lhd_train.py train --feats "$feats,$L\feats_heldout_s42.pkl" @V --out "$L\lhd_e5_s42.pt" --epochs 12 --eps 0.0 --objective recall @HO
"=== E6: eps 0.01, recall objective, held-out only ==="
& $py lhd_train.py train --feats "$L\feats_heldout_s42.pkl" @V --out "$L\lhd_e6_s42.pt" --epochs 30 --lr 5e-4 --eps 0.01 --objective recall
"##### [E13b] selection on test #####"
foreach ($v in @("lhd_e1", "lhd_e2", "lhd_e3", "lhd_e4", "lhd_e5", "lhd_e6")) {
  "=== $v ==="
  & $py lhd_train.py select --feats $te --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s42.pkl" --ckpt "$L\${v}_s42.pt" --out "$L\sel_${v}_s42.pkl" --ref-sel "$R\final2_s42_sel.pkl" --ref-vhd "$R\sel_vhd_s42.pkl" --fixed-cfg $fixed --metrics "$L\metrics_${v}_s42.json"
}
"##### E13b DONE #####"

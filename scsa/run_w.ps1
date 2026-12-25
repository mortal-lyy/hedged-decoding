# W: main method (learned weights, label objective) on WebQSP (own scorer ret_webqsp_s42, bge embeddings data\emb, own ranker ret_chain_webqsp_s42).
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $E = "D:\scsa_work\data\emb"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"; $RK = "$R\rank"; $G = "$L\grid"
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"
"##### [W] scores #####"
if (-not (Test-Path "$R\scores_webqsp_val_s42.pkl")) { & $py retriever.py infer --pkl "$P\webqsp_val.pkl" --emb-dir $E --ckpt "$R\ret_webqsp_s42.pt" --out "$R\scores_webqsp_val_s42.pkl" | Select-String saved }
foreach ($sp in @("webqsp_train", "webqsp_val", "webqsp_test")) {
  if (-not (Test-Path "$RK\rank_${sp}_s42.pkl")) { & $py retriever.py infer --pkl "$P\$sp.pkl" --emb-dir $E --ckpt "$R\ret_chain_webqsp_s42.pt" --out "$RK\rank_${sp}_s42.pkl" | Select-String saved }
}
"##### [W] features + val grid #####"
foreach ($sp in @("webqsp_train", "webqsp_val", "webqsp_test")) {
  if (-not (Test-Path "$L\featsU_${sp}_s42.pkl")) { & $py lhd_build.py --pkl "$P\$sp.pkl" --scores "$R\scores_${sp}_s42.pkl" --rank-scores "$RK\rank_${sp}_s42.pkl" --out "$L\featsU_${sp}_s42.pkl" --workers 5 | Select-String questions }
}
if (-not (Test-Path "$L\featsU_webqsp_test_all_s42.pkl")) { & $py lhd_build.py --pkl "$P\webqsp_test.pkl" --scores "$R\scores_webqsp_test_s42.pkl" --rank-scores "$RK\rank_webqsp_test_s42.pkl" --out "$L\featsU_webqsp_test_all_s42.pkl" --include-nogold --workers 5 | Select-String questions }
if (-not (Test-Path "$G\grid_webqsp_val_s42.json")) { & $py lhd_oracle.py --pkl "$P\webqsp_val.pkl" --scores "$R\scores_webqsp_val_s42.pkl" --out "$G\grid_webqsp_val_s42.json" --workers 5 | Select-String "K= 50 ALL" }
$fixed = "$L\fixed_cfg_webqsp_s42.json"
& $py -c "import json,numpy as np; g=json.load(open(r'$G\grid_webqsp_val_s42.json'))['per_question']; cf=sorted({k.rsplit('|',1)[0] for k in next(iter(g.values()))['grid']}); out={str(K): max(cf, key=lambda c: np.mean([q['grid'][c+'|'+str(K)] for q in g.values()])) for K in (25,50,100)}; json.dump(out, open(r'$fixed','w')); print('webqsp fixed cfg', out)"
"##### [W] training + selection #####"
if (-not (Test-Path "$L\lhdL_webqsp_s42.pt")) { & $py lhd_train.py train --feats "$L\featsU_webqsp_train_s42.pkl" --val-feats "$L\featsU_webqsp_val_s42.pkl" --val-pkl "$P\webqsp_val.pkl" --val-scores "$R\scores_webqsp_val_s42.pkl" --out "$L\lhdL_webqsp_s42.pt" --epochs 6 --eps 0.01 --objective label | Select-String "best|epoch -1" }
& $py lhd_train.py select --feats "$L\featsU_webqsp_test_s42.pkl" --pkl "$P\webqsp_test.pkl" --scores "$R\scores_webqsp_test_s42.pkl" --ckpt "$L\lhdL_webqsp_s42.pt" --out "$L\sel_lhdL_webqsp_s42.pkl" --ref-sel "$R\sel_webqsp_s42.pkl" --ref-vhd "$R\sel_vhd_webqsp_s42.pkl" --fixed-cfg $fixed --metrics "$L\metrics_lhdL_webqsp_s42.json" | Select-String "^K= *(25|50|100) ALL"
& $py lhd_train.py select --feats "$L\featsU_webqsp_test_all_s42.pkl" --pkl "$P\webqsp_test.pkl" --scores "$R\scores_webqsp_test_s42.pkl" --ckpt "$L\lhdL_webqsp_s42.pt" --out "$L\sel_lhdL_webqsp_all_s42.pkl" --metrics "$L\metrics_lhdL_webqsp_all_s42.json" | Select-String "^K= *50 ALL"
"##### [W] reader + Hit/F1 #####"
if (-not (Test-Path "$R\reader_webqsp_lhdL_50_all.json")) { & $py reader.py --pkl "$P\webqsp_test.pkl" --sel "$L\sel_lhdL_webqsp_all_s42.pkl" --strategy lhd --k 50 --out "$R\reader_webqsp_lhdL_50_all.json" --workers 6 | Select-String "EM-Hits|tokens|jobs" }
& $py std_metrics.py --pkl "$P\webqsp_test.pkl" --jsons topk=reader_webqsp_topk_50_all.json star=reader_webqsp_star_50_all.json ecd=reader_webqsp_ecd_50_all.json vhd=reader_webqsp_vhd3_50_all.json hyb=reader_webqsp_hyb_50_all.json lhdL=reader_webqsp_lhdL_50_all.json
"##### W DONE #####"

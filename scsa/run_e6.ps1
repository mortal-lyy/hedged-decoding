# E6: concave (submodular) vs additive expected-coverage objective; also candidate count m=5 vs m=20. GTSQA 3 seeds + CWQ.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"
Set-Location "C:\Users\user\scsa"
foreach ($s in @(42, 43, 44)) {
  foreach ($m in @(5, 20)) {
    "=== GTSQA seed $s m=$m ==="
    & $py assemble.py --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s$s.pkl" --ks 25 50 100 --out "$R\e6_gtsqa_s${s}_m$m.json" --save-sel "$R\sel_e6_s${s}_m$m.pkl" --strategies topk ecd ecd_concave --top-m $m --k-sketch 5 | Select-String "^== |K="
    & $py significance.py --pkl "$P\test.pkl" --sel "$R\sel_e6_s${s}_m$m.pkl" --k 50 --pairs ecd_concave:ecd ecd_concave:topk | Select-String "ALL|unseen_graph"
    & $py significance.py --pkl "$P\test.pkl" --sel "$R\sel_e6_s${s}_m$m.pkl" --k 25 --pairs ecd_concave:ecd | Select-String "ALL"
  }
}
"=== CWQ seed 42 m=5 ==="
& $py assemble.py --pkl "$P\cwq_test.pkl" --scores "$R\scores_cwq_test_s42.pkl" --ks 25 50 100 --out "$R\e6_cwq_s42_m5.json" --save-sel "$R\sel_e6_cwq_s42_m5.pkl" --strategies topk ecd ecd_concave --top-m 5 --k-sketch 5 | Select-String "^== |K="
& $py significance.py --pkl "$P\cwq_test.pkl" --sel "$R\sel_e6_cwq_s42_m5.pkl" --k 50 --pairs ecd_concave:ecd ecd_concave:topk | Select-String "ALL"
"##### E6 DONE #####"

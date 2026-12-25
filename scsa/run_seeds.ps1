# Robustness: extra seeds for the gold-label retriever, then assemble. Run from C:\Users\user\scsa
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$env:HF_HUB_OFFLINE = "1"
$P = "D:\scsa_work\data\proc"; $E = "D:\scsa_work\data\emb"; $R = "D:\scsa_work\runs"
Set-Location "C:\Users\user\scsa"
foreach ($s in @(43, 44)) {
  "=== seed $s ==="
  & $py retriever.py train --train "$P\train.pkl" --val "$P\val.pkl" --emb-dir $E --out "$R\ret_gold_s$s.pt" --labels gold --seed $s --epochs 12 --patience 4
  & $py retriever.py infer --pkl "$P\test.pkl" --emb-dir $E --ckpt "$R\ret_gold_s$s.pt" --out "$R\scores_gold_s$s.pkl"
  & $py assemble.py --pkl "$P\test.pkl" --scores "$R\scores_gold_s$s.pkl" --sketch "$R\sketch_test.pkl" --ks 25 50 100 200 --out "$R\results_gold_s$s.json" --save-sel "$R\sel_gold_s$s.pkl"
}
"=== DONE SEEDS ==="

# Serial restart of all remaining experiments (one process at a time). Run from C:\Users\user\scsa
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$env:HF_HUB_OFFLINE = "1"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$P = "D:\scsa_work\data\proc"; $E = "D:\scsa_work\data\emb"; $R = "D:\scsa_work\runs"
Set-Location "C:\Users\user\scsa"

"##### [A] READER (DeepSeek) #####"
& $py reader.py --pkl "$P\test.pkl" --sel "$R\sel_gold_s42.pkl" --strategy topk --k 50 --no-evidence --out "$R\reader_noevidence.json" --workers 6
foreach ($st in @("topk", "star", "scsa", "scsa_oracle")) {
  "=== $st K=50 ==="
  & $py reader.py --pkl "$P\test.pkl" --sel "$R\sel_gold_s42.pkl" --strategy $st --k 50 --out "$R\reader_${st}_50.json" --workers 6
}
foreach ($st in @("topk", "scsa")) {
  "=== $st K=100 ==="
  & $py reader.py --pkl "$P\test.pkl" --sel "$R\sel_gold_s42.pkl" --strategy $st --k 100 --out "$R\reader_${st}_100.json" --workers 6
}

"##### [B] ASSEMBLY ABLATIONS #####"
foreach ($cfg in @(@("D2",2,3,0.0), @("D4",4,3,0.0), @("M1",3,1,0.0), @("M5",3,5,0.0), @("C6",3,3,0.6))) {
  $tag=$cfg[0]; "=== $tag depth=$($cfg[1]) top_m=$($cfg[2]) conf=$($cfg[3]) ==="
  & $py assemble.py --pkl "$P\test.pkl" --scores "$R\scores_gold_s42.pkl" --sketch "$R\sketch_test.pkl" --ks 25 100 --out "$R\abl_$tag.json" --strategies star scsa --uniform-depth $cfg[1] --top-m $cfg[2] --conf-th $cfg[3] | Select-String "^(star|scsa) |^== "
}
foreach ($q in @(0.7, 0.85)) {
  "=== quantile $q ==="
  & $py assemble.py --pkl "$P\test.pkl" --scores "$R\scores_gold_s42.pkl" --sketch "$R\sketch_test.pkl" --ks 25 100 --out "$R\abl_q$q.json" --strategies scsa --depth-quantile $q | Select-String "^scsa |^== "
}

"##### [C] CLASS-WEIGHTED SKETCH #####"
& $py sketch.py train --train "$P\train.pkl" --val "$P\val.pkl" --emb-dir $E --out "$R\sketch_cw.pt" --epochs 15 --class-weight
& $py sketch.py predict --pkl "$P\test.pkl" --emb-dir $E --ckpt "$R\sketch_cw.pt" --out "$R\sketch_test_cw.pkl"
"=== assemble with class-weighted sketch ==="
& $py assemble.py --pkl "$P\test.pkl" --scores "$R\scores_gold_s42.pkl" --sketch "$R\sketch_test_cw.pkl" --ks 25 100 --out "$R\abl_cw.json" --strategies scsa | Select-String "^scsa |^== "
"=== class-weighted sketch + quantile 0.7 ==="
& $py assemble.py --pkl "$P\test.pkl" --scores "$R\scores_gold_s42.pkl" --sketch "$R\sketch_test_cw.pkl" --ks 25 100 --out "$R\abl_cw_q07.json" --strategies scsa --depth-quantile 0.7 | Select-String "^scsa |^== "

"##### [D] EXTRA SEEDS #####"
foreach ($s in @(43, 44)) {
  "=== seed $s ==="
  & $py retriever.py train --train "$P\train.pkl" --val "$P\val.pkl" --emb-dir $E --out "$R\ret_gold_s$s.pt" --labels gold --seed $s --epochs 12 --patience 4
  & $py retriever.py infer --pkl "$P\test.pkl" --emb-dir $E --ckpt "$R\ret_gold_s$s.pt" --out "$R\scores_gold_s$s.pkl"
  & $py assemble.py --pkl "$P\test.pkl" --scores "$R\scores_gold_s$s.pkl" --sketch "$R\sketch_test.pkl" --ks 25 50 100 200 --out "$R\results_gold_s$s.json" --save-sel "$R\sel_gold_s$s.pkl" | Select-String "^(topk|star|scsa|scsa_oracle|prim) |^== "
}
"##### ALL DONE #####"

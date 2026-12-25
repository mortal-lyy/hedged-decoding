# E12e: one-epoch chain-listwise fine-tune with lambda=1 (sum cost) kept only as a candidate RANKER for hybrid decoding.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"; $C = "$R\chains"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
$train = (((0..2) + (5..21)) | ForEach-Object { "$S\train_s{0:D2}.pkl" -f $_ }) -join ","
"##### [E12e] chain-listwise fine-tune lambda=1, 1 epoch (ranker) #####"
if (-not (Test-Path "$R\ret_chainH_s42.pt")) { & $py retriever.py train --train $train --val "$P\hardval.pkl" --emb-dir $E --out "$R\ret_chainH_s42.pt" --labels gold --seed 42 --epochs 1 --patience 1 --lr 1e-4 --init "$R\ret_full_gte_s42.pt" --chain-dir $C --chain-weight 1.0 --chain-loss listwise --val-metric star50 }
foreach ($sp in @("test", "hardval")) {
  if (-not (Test-Path "$R\scores_chainH_${sp}_s42.pkl")) { & $py retriever.py infer --pkl "$P\$sp.pkl" --emb-dir $E --ckpt "$R\ret_chainH_s42.pt" --out "$R\scores_chainH_${sp}_s42.pkl" | Select-String "saved" }
}
"##### E12e DONE #####"

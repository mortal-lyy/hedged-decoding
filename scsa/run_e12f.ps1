# E12f: path-aligned ranker (chain-listwise, lambda=0.01, 1 epoch) for seeds 43/44 -> structure-hedged hybrid decoding on test.
# Waits for E12e (GPU) and for each seed's shard scores produced by E13s.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"; $H = "$R\hn"; $C = "$R\chains"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
while (-not (Select-String -Path "D:\scsa_work\e12e_log.txt" -Pattern "E12e DONE" -Quiet)) { Start-Sleep -Seconds 60 }
$ids = (0..2) + (5..21)
foreach ($sd in @(43, 44)) {
  $last = "$H\scores_train_s21_s$sd.pkl"
  while (-not (Test-Path $last)) { Start-Sleep -Seconds 60 }
  Start-Sleep -Seconds 60
  "##### [E12f] seed ${sd}: chain mining #####"
  New-Item -ItemType Directory -Force "$C\s$sd" | Out-Null
  foreach ($i in $ids) {
    $sh = "$S\train_s{0:D2}.pkl" -f $i; $sc = "$H\scores_train_s{0:D2}_s$sd.pkl" -f $i; $o = "$C\s$sd\chains_train_s{0:D2}.pkl" -f $i
    if (-not (Test-Path $o)) { & $py pathtrain_chains.py --pkl $sh --scores $sc --out $o --workers 6 | Select-String "questions" }
  }
  "##### [E12f] seed ${sd}: ranker training (1 epoch, lambda 0.01) #####"
  $train = ($ids | ForEach-Object { "$S\train_s{0:D2}.pkl" -f $_ }) -join ","
  if (-not (Test-Path "$R\ret_chain_s$sd.pt")) { & $py retriever.py train --train $train --val "$P\hardval.pkl" --emb-dir $E --out "$R\ret_chain_s$sd.pt" --labels gold --seed $sd --epochs 1 --patience 1 --lr 1e-4 --init "$R\ret_full_gte_s$sd.pt" --chain-dir "$C\s$sd" --chain-weight 0.01 --chain-loss listwise --val-metric star50 }
  foreach ($sp in @("test", "hardval")) {
    if (-not (Test-Path "$R\scores_chain_${sp}_s$sd.pkl")) { & $py retriever.py infer --pkl "$P\$sp.pkl" --emb-dir $E --ckpt "$R\ret_chain_s$sd.pt" --out "$R\scores_chain_${sp}_s$sd.pkl" | Select-String "saved" }
  }
  "##### [E12f] seed ${sd}: hybrid decoding on test #####"
  foreach ($m in @(10, 20)) {
    & $py pathtrain_hybrid2.py --pkl "$P\test.pkl" --base "$R\scores_full_gte_test_s$sd.pkl" --rankers "chain=$R\scores_chain_test_s$sd.pkl" --cfg "$m,1.0" --out "$R\e12_hybrid2_test_m${m}_s$sd.json" --sel "$R\sel_hyb_chain_m${m}_s$sd.pkl" --ref-sel "$R\final2_s${sd}_sel.pkl" --ref-vhd "$R\sel_vhd_s$sd.pkl" --workers 6 | Select-String "==|  "
  }
}
"##### E12f DONE #####"

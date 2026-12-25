# E8: CWQ variance (scorer seeds 43/44, val-chosen configs, single test runs) + second reader (local Qwen2.5-7B) on CWQ.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"
$rt = $env:LLAMA_CPP_DIR   # folder that contains llama-server.exe
$m = $env:QWEN_GGUF   # path to qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
Set-Location "C:\Users\user\scsa"
$train = ((0..5) | ForEach-Object { "$P\shards\cwq_train_s{0:D2}.pkl" -f $_ }) -join ","
foreach ($s in @(43, 44)) {
  "##### [E8a] CWQ scorer seed $s #####"
  if (-not (Test-Path "$R\ret_cwq_s$s.pt")) { & $py retriever.py train --train $train --val "$P\cwq_val.pkl" --emb-dir $E --out "$R\ret_cwq_s$s.pt" --labels gold --seed $s --epochs 8 --patience 3 | Select-String "best" }
  if (-not (Test-Path "$R\scores_cwq_test_s$s.pkl")) { & $py retriever.py infer --pkl "$P\cwq_test.pkl" --emb-dir $E --ckpt "$R\ret_cwq_s$s.pt" --out "$R\scores_cwq_test_s$s.pkl" }
  if (-not (Test-Path "$R\scores_cwq_val_s$s.pkl")) { & $py retriever.py infer --pkl "$P\cwq_val.pkl" --emb-dir $E --ckpt "$R\ret_cwq_s$s.pt" --out "$R\scores_cwq_val_s$s.pkl" }
  & $py tune_decoding.py --pkl "$P\cwq_val.pkl" --scores "$R\scores_cwq_val_s$s.pkl" --out "$R\tuning_cwq_val_s$s.json" --cfg-out "cfg_cwq_val_s$s.json" | Select-String "best"
  & $py final_eval.py --pkl "$P\cwq_test.pkl" --scores "$R\scores_cwq_test_s$s.pkl" --cfg "cfg_cwq_val_s$s.json" --out-prefix "$R\final_cwq_s$s" | Select-String "^K="
}
"##### [E8b] Qwen2.5-7B reader on CWQ (K=50): topk / star / ecd #####"
$srv = Start-Process -FilePath "$rt\llama-server.exe" -ArgumentList "-m `"$m`" --port 8089 --host 127.0.0.1 -ngl 99 -c 12288 --parallel 3 --threads 8 --flash-attn on" -PassThru -WindowStyle Hidden
$ok = $false
for ($i = 0; $i -lt 60; $i++) { Start-Sleep -Seconds 3; try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:8089/health" -TimeoutSec 5; if ($h.status -eq "ok") { $ok = $true; break } } catch {} }
"server ready: $ok"
foreach ($st in @("topk", "star", "ecd")) {
  "=== qwen cwq $st K=50 ==="
  & $py reader.py --pkl "$P\cwq_test.pkl" --sel "$R\sel_cwq_s42.pkl" --strategy $st --k 50 --out "$R\readerQ_cwq_${st}_50.json" --workers 3 --model local --base-url "http://127.0.0.1:8089/v1" --api-key x --no-thinking-flag | Select-String "EM-Hits|jobs"
}
Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue
& $py reader_sig2.py readerQ_cwq_star_50.json:readerQ_cwq_topk_50.json readerQ_cwq_ecd_50.json:readerQ_cwq_topk_50.json
"##### E8 DONE #####"

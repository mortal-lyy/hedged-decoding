# E9: reader accuracy of Star and ECD at K=25 (seed-42 strong-scorer selections) with DeepSeek and Qwen2.5-7B,
# needed after dropping HHR from the paper (token-efficiency claim). Also ECD/Star at K=100 for DeepSeek.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$rt = $env:LLAMA_CPP_DIR   # folder that contains llama-server.exe
$m = $env:QWEN_GGUF   # path to qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
"##### [E9a] DeepSeek star/ecd K=25, K=100 #####"
foreach ($st in @("star", "ecd")) {
  foreach ($k in @(25, 100)) {
    "=== deepseek $st K=$k ==="
    & $py reader.py --pkl "$P\test.pkl" --sel "$R\final2_s42_sel.pkl" --strategy $st --k $k --out "$R\readerD_${st}_${k}_r1.json" --workers 6 | Select-String "EM-Hits|tokens"
  }
}
"##### [E9b] Qwen star/ecd K=25 #####"
$srv = Start-Process -FilePath "$rt\llama-server.exe" -ArgumentList "-m `"$m`" --port 8089 --host 127.0.0.1 -ngl 99 -c 12288 --parallel 3 --threads 8 --flash-attn on" -PassThru -WindowStyle Hidden
$ok = $false
for ($i = 0; $i -lt 60; $i++) { Start-Sleep -Seconds 3; try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:8089/health" -TimeoutSec 5; if ($h.status -eq "ok") { $ok = $true; break } } catch {} }
"server ready: $ok"
foreach ($st in @("star", "ecd")) {
  "=== qwen $st K=25 ==="
  & $py reader.py --pkl "$P\test.pkl" --sel "$R\final2_s42_sel.pkl" --strategy $st --k 25 --out "$R\readerQ_${st}_25.json" --workers 3 --model local --base-url "http://127.0.0.1:8089/v1" --api-key x --no-thinking-flag | Select-String "EM-Hits|tokens|jobs"
}
Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue
"##### [E9c] significance #####"
& $py reader_sig2.py readerD_star_25_r1.json:readerD_topk_50_r1.json readerD_ecd_25_r1.json:readerD_topk_50_r1.json readerD_star_25_r1.json:readerD_topk_25_r1.json readerD_star_100_r1.json:readerD_topk_50_r1.json readerQ_star_25.json:readerQ_topk_50.json readerQ_ecd_25.json:readerQ_topk_50.json readerQ_star_25.json:readerQ_topk_25.json
"##### E9 DONE #####"

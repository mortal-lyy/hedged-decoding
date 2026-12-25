# Item 4: open-source reader (Qwen2.5-7B-Instruct Q4_K_M via llama.cpp Vulkan server) on full test set + DeepSeek re-runs.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$rt = $env:LLAMA_CPP_DIR   # folder that contains llama-server.exe
$m = $env:QWEN_GGUF   # path to qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"
Set-Location "C:\Users\user\scsa"
"##### [4a] start local Qwen server #####"
$srv = Start-Process -FilePath "$rt\llama-server.exe" -ArgumentList "-m `"$m`" --port 8089 --host 127.0.0.1 -ngl 99 -c 12288 --parallel 3 --threads 8 --flash-attn on" -PassThru -WindowStyle Hidden
$ok = $false
for ($i = 0; $i -lt 60; $i++) { Start-Sleep -Seconds 3; try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:8089/health" -TimeoutSec 5; if ($h.status -eq "ok") { $ok = $true; break } } catch {} }
"server ready: $ok"
"##### [4b] Qwen reader, strong-scorer selections (final2_s42), K=50 for five strategies, K=25 for topk/hhr #####"
foreach ($st in @("topk", "star", "mix", "ecd", "hhr")) {
  "=== qwen $st K=50 ==="
  & $py reader.py --pkl "$P\test.pkl" --sel "$R\final2_s42_sel.pkl" --strategy $st --k 50 --out "$R\readerQ_${st}_50.json" --workers 3 --model local --base-url "http://127.0.0.1:8089/v1" --api-key x --no-thinking-flag | Select-String "EM-Hits|tokens|jobs"
}
foreach ($st in @("topk", "hhr")) {
  "=== qwen $st K=25 ==="
  & $py reader.py --pkl "$P\test.pkl" --sel "$R\final2_s42_sel.pkl" --strategy $st --k 25 --out "$R\readerQ_${st}_25.json" --workers 3 --model local --base-url "http://127.0.0.1:8089/v1" --api-key x --no-thinking-flag | Select-String "EM-Hits|tokens|jobs"
}
"##### [4c] stop server #####"
Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue
"##### [4d] DeepSeek reader on the same strong-scorer selections, two independent runs for variance #####"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
foreach ($st in @("topk", "star", "mix", "ecd", "hhr")) {
  "=== deepseek $st K=50 run1 ==="
  & $py reader.py --pkl "$P\test.pkl" --sel "$R\final2_s42_sel.pkl" --strategy $st --k 50 --out "$R\readerD_${st}_50_r1.json" --workers 6 | Select-String "EM-Hits|tokens"
}
foreach ($st in @("topk", "hhr")) {
  "=== deepseek $st K=50 run2 ==="
  & $py reader.py --pkl "$P\test.pkl" --sel "$R\final2_s42_sel.pkl" --strategy $st --k 50 --out "$R\readerD_${st}_50_r2.json" --workers 6 | Select-String "EM-Hits|tokens"
  "=== deepseek $st K=25 ==="
  & $py reader.py --pkl "$P\test.pkl" --sel "$R\final2_s42_sel.pkl" --strategy $st --k 25 --out "$R\readerD_${st}_25_r1.json" --workers 6 | Select-String "EM-Hits|tokens"
}
"##### ITEM 4 DONE #####"

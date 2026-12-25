# A1: main method = learned weights, label objective (lhdL). DeepSeek readers 3 seeds @25/@50; then A2 (run_b3: stacking seed 44 + stack readers);
# then Qwen readers for lhdL seed 42.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"
$rt = $env:LLAMA_CPP_DIR   # folder that contains llama-server.exe
$m = $env:QWEN_GGUF   # path to qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"
if (-not (Test-Path "$L\sel_lhdL_s42.pkl")) { Copy-Item "$L\sel_f_label_s42.pkl" "$L\sel_lhdL_s42.pkl" }
"##### [A1] DeepSeek readers, main method (label objective), 3 seeds #####"
foreach ($sd in @(42, 43, 44)) {
  foreach ($k in @(25, 50)) {
    if (-not (Test-Path "$R\readerD_lhdL_${k}_s$sd.json")) { & $py reader.py --pkl "$P\test.pkl" --sel "$L\sel_lhdL_s$sd.pkl" --strategy lhd --k $k --out "$R\readerD_lhdL_${k}_s$sd.json" --workers 6 | Select-String "EM-Hits|tokens" }
  }
}
"##### [A2] stacking seed 44 + stack readers 43/44 #####"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File C:\Users\user\scsa\run_b3.ps1
"##### [A1] Qwen readers, main method seed 42 #####"
$srv = Start-Process -FilePath "$rt\llama-server.exe" -ArgumentList "-m `"$m`" --port 8089 --host 127.0.0.1 -ngl 99 -c 12288 --parallel 3 --threads 8 --flash-attn on" -PassThru -WindowStyle Hidden
for ($i = 0; $i -lt 80; $i++) { Start-Sleep -Seconds 3; try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:8089/health" -TimeoutSec 5; if ($h.status -eq "ok") { break } } catch {} }
foreach ($k in @(25, 50)) {
  if (-not (Test-Path "$R\readerQ_lhdL_${k}.json")) { & $py reader.py --pkl "$P\test.pkl" --sel "$L\sel_lhdL_s42.pkl" --strategy lhd --k $k --out "$R\readerQ_lhdL_${k}.json" --workers 3 --model local --base-url "http://127.0.0.1:8089/v1" --api-key x --no-thinking-flag | Select-String "EM-Hits|tokens|jobs" }
}
Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue
"##### A1 DONE #####"

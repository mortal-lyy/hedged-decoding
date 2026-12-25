# M4: readers for lhdB (waits for M1): DeepSeek @25/@50 three seeds; Qwen seed 42 @25/@50.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"
$rt = $env:LLAMA_CPP_DIR   # folder that contains llama-server.exe
$m = $env:QWEN_GGUF   # path to qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"
while (-not (Select-String -Path "D:\scsa_work\m1_log.txt" -Pattern "M1 DONE" -Quiet)) { Start-Sleep -Seconds 60 }
foreach ($sd in @(42, 43, 44)) {
  foreach ($k in @(25, 50)) {
    if (-not (Test-Path "$R\readerD_lhdB_${k}_s$sd.json")) { & $py reader.py --pkl "$P\test.pkl" --sel "$L\sel_lhdB_s$sd.pkl" --strategy lhd --k $k --out "$R\readerD_lhdB_${k}_s$sd.json" --workers 6 | Select-String "EM-Hits|tokens" }
  }
}
while (-not (Select-String -Path "D:\scsa_work\m1_log.txt" -Pattern "M1 DONE" -Quiet)) { Start-Sleep -Seconds 60 }
$srv = Start-Process -FilePath "$rt\llama-server.exe" -ArgumentList "-m `"$m`" --port 8089 --host 127.0.0.1 -ngl 99 -c 12288 --parallel 3 --threads 8 --flash-attn on" -PassThru -WindowStyle Hidden
for ($i = 0; $i -lt 80; $i++) { Start-Sleep -Seconds 3; try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:8089/health" -TimeoutSec 5; if ($h.status -eq "ok") { break } } catch {} }
foreach ($k in @(25, 50)) {
  if (-not (Test-Path "$R\readerQ_lhdB_${k}.json")) { & $py reader.py --pkl "$P\test.pkl" --sel "$L\sel_lhdB_s42.pkl" --strategy lhd --k $k --out "$R\readerQ_lhdB_${k}.json" --workers 3 --model local --base-url "http://127.0.0.1:8089/v1" --api-key x --no-thinking-flag | Select-String "EM-Hits|tokens|jobs" }
}
Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue
"##### M4 DONE #####"

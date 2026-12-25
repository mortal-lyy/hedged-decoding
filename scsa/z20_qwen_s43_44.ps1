# Qwen local reader, seeds 43/44 (GTSQA): lhdL @25/@50 then vhdS @25/@50.
# Mirrors run_a1.ps1 server launch. Log: D:\scsa_work\runs\ext\z20_qwen_log.txt
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"
$rt = $env:LLAMA_CPP_DIR   # folder that contains llama-server.exe
$m = $env:QWEN_GGUF   # path to qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"; $env:KMP_DUPLICATE_LIB_OK = "TRUE"
Start-Transcript -Path "$R\ext\z20_qwen_log.txt" -Append
"##### [Z20] Qwen local reader s43/s44 start $(Get-Date -Format s) #####"
$srv = Start-Process -FilePath "$rt\llama-server.exe" -ArgumentList "-m `"$m`" --port 8089 --host 127.0.0.1 -ngl 99 -c 12288 --parallel 3 --threads 8 --flash-attn on" -PassThru -WindowStyle Hidden
$ok = $false
for ($i = 0; $i -lt 100; $i++) {
  Start-Sleep -Seconds 3
  try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:8089/health" -TimeoutSec 5; if ($h.status -eq "ok") { $ok = $true; break } } catch {}
}
"server ready: $ok (pid $($srv.Id))"
if (-not $ok) { "##### [Z20] SERVER FAILED #####"; Stop-Transcript; exit 1 }

"##### [Z20] phase 1: lhdL s43/s44 #####"
foreach ($sd in @(43, 44)) {
  foreach ($k in @(25, 50)) {
    if (-not (Test-Path "$R\readerQ_lhdL_${k}_s$sd.json")) {
      & $py reader.py --pkl "$P\test.pkl" --sel "$L\sel_lhdL_s$sd.pkl" --strategy lhd --k $k --out "$R\readerQ_lhdL_${k}_s$sd.json" --workers 3 --model local --base-url "http://127.0.0.1:8089/v1" --api-key x --no-thinking-flag | Select-String "EM-Hits|tokens|jobs"
    }
  }
}

"##### [Z20] phase 2: vhdS s43/s44 #####"
foreach ($sd in @(43, 44)) {
  foreach ($k in @(25, 50)) {
    if (-not (Test-Path "$R\readerQ_vhdS_${k}_s$sd.json")) {
      & $py reader.py --pkl "$P\test.pkl" --sel "$R\sel_vhdS_s$sd.pkl" --strategy vhdS --k $k --out "$R\readerQ_vhdS_${k}_s$sd.json" --workers 3 --model local --base-url "http://127.0.0.1:8089/v1" --api-key x --no-thinking-flag | Select-String "EM-Hits|tokens|jobs"
    }
  }
}

Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue
"##### [Z20] DONE $(Get-Date -Format s) #####"
Stop-Transcript

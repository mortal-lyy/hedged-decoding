# Group D (part 2): waits for A' (lhdU seeds 43/44) and B (stacking) -> DeepSeek readers; then Qwen readers (seed 42) for hybrid, lhdU, vhdS after E DONE.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"
$rt = $env:LLAMA_CPP_DIR   # folder that contains llama-server.exe
$m = $env:QWEN_GGUF   # path to qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"
while (-not ((Select-String -Path "D:\scsa_work\a2_log.txt" -Pattern "A' DONE" -Quiet) -and (Select-String -Path "D:\scsa_work\d_log.txt" -Pattern "D\+B DONE" -Quiet))) { Start-Sleep -Seconds 60 }
"##### [D1b] DeepSeek readers: lhdU seeds 43/44; stacking vhdS seed 42 #####"
foreach ($sd in @(43, 44)) {
  foreach ($k in @(25, 50)) {
    if (-not (Test-Path "$R\readerD_lhdU_${k}_s$sd.json")) { & $py reader.py --pkl "$P\test.pkl" --sel "$L\sel_lhdU_s$sd.pkl" --strategy lhd --k $k --out "$R\readerD_lhdU_${k}_s$sd.json" --workers 6 | Select-String "EM-Hits|tokens" }
  }
}
foreach ($k in @(25, 50)) {
  if (-not (Test-Path "$R\readerD_vhdS_${k}_s42.json")) { & $py reader.py --pkl "$P\test.pkl" --sel "$R\sel_vhdS_s42.pkl" --strategy vhdS --k $k --out "$R\readerD_vhdS_${k}_s42.json" --workers 6 | Select-String "EM-Hits|tokens" }
}
while (-not (Select-String -Path "D:\scsa_work\e_log.txt" -Pattern "E DONE" -Quiet)) { Start-Sleep -Seconds 60 }
"##### [D2] Qwen readers seed 42: hybrid, lhdU, vhdS @25/@50 #####"
$srv = Start-Process -FilePath "$rt\llama-server.exe" -ArgumentList "-m `"$m`" --port 8089 --host 127.0.0.1 -ngl 99 -c 12288 --parallel 3 --threads 8 --flash-attn on" -PassThru -WindowStyle Hidden
for ($i = 0; $i -lt 80; $i++) { Start-Sleep -Seconds 3; try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:8089/health" -TimeoutSec 5; if ($h.status -eq "ok") { break } } catch {} }
foreach ($job in @(@("hyb", "$R\sel_hyb_chain_m10_s42.pkl", 25), @("hyb", "$R\sel_hyb_chain_m20_s42.pkl", 50), @("lhd", "$L\sel_lhdU_s42.pkl", 25), @("lhd", "$L\sel_lhdU_s42.pkl", 50), @("vhdS", "$R\sel_vhdS_s42.pkl", 25), @("vhdS", "$R\sel_vhdS_s42.pkl", 50))) {
  $st = $job[0]; $sel = $job[1]; $k = $job[2]; $tag = if ($st -eq "lhd") { "lhdU" } else { $st }
  if (-not (Test-Path "$R\readerQ_${tag}_${k}.json")) { & $py reader.py --pkl "$P\test.pkl" --sel $sel --strategy $st --k $k --out "$R\readerQ_${tag}_${k}.json" --workers 3 --model local --base-url "http://127.0.0.1:8089/v1" --api-key x --no-thinking-flag | Select-String "EM-Hits|tokens|jobs" }
}
Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue
"##### D2 DONE #####"

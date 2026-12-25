# Group E: E1 second verifier = local Qwen2.5-7B (VHD-3 pipeline, seed 42); E2 LLM direct triple re-ranking baseline (DeepSeek, seed 42).
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"
$rt = $env:LLAMA_CPP_DIR   # folder that contains llama-server.exe
$m = $env:QWEN_GGUF   # path to qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"
"##### [E2] LLM direct re-ranking of top-100 triples (DeepSeek), seed 42 #####"
& $py llm_rerank_baseline.py --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s42.pkl" --tag llmrr_s42 --n 100 --ks 25 50 --out-metrics "$R\llmrr_gtsqa_s42_metrics.json" --sel "$R\sel_llmrr_s42.pkl" --workers 6
"##### [E1] Qwen2.5-7B as verifier (VHD-3), seed 42 #####"
$srv = Start-Process -FilePath "$rt\llama-server.exe" -ArgumentList "-m `"$m`" --port 8089 --host 127.0.0.1 -ngl 99 -c 16384 --parallel 3 --threads 8 --flash-attn on" -PassThru -WindowStyle Hidden
$ok = $false
for ($i = 0; $i -lt 80; $i++) { Start-Sleep -Seconds 3; try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:8089/health" -TimeoutSec 5; if ($h.status -eq "ok") { $ok = $true; break } } catch {} }
"server ok: $ok"
& $py vhd.py run --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s42.pkl" --tag gtsqa_s42_qwen --variant vhd3 --n_e 10 --cfg cfg_vhd_vhd3.json --out-metrics "$R\vhdQ_gtsqa_s42_metrics.json" --sel "$R\sel_vhdQ_s42.pkl" --sel-key vhdQ --workers 3 --model local --base-url "http://127.0.0.1:8089/v1" --api-key x --no-thinking-flag
Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue
"##### E DONE #####"

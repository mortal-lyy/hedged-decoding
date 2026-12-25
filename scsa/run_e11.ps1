# E11: VHD (verified hedged decoding) — tuning on hard-val, GTSQA 3 seeds, readers, CWQ 3 seeds, WebQSP, analysis.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"
$rt = $env:LLAMA_CPP_DIR   # folder that contains llama-server.exe
$m = $env:QWEN_GGUF   # path to qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
Set-Location "C:\Users\user\scsa"
if (-not $env:DEEPSEEK_API_KEY) { throw "Set the DEEPSEEK_API_KEY environment variable before running this script." }
$env:PYTHONUTF8 = "1"

"##### [E11-0] tune on hard-val #####"
& $py tune_vhd.py --workers 6
& $py -c "import json; c=json.load(open('cfg_vhd.json')); [json.dump(c[v], open(f'cfg_vhd_{v}.json','w'), indent=1) for v in c]; print({v:{k:c[v][k]['n_e'] for k in c[v]} for v in c})"
$ne2 = & $py -c "import json; print(json.load(open('cfg_vhd.json'))['vhd2']['50']['n_e'])"
"vhd2 shortlist size n_e = $ne2"

function Run-VHD($tag, $pkl, $scores, $sel) {
  "=== $tag vhd2 ==="
  & $py vhd.py run --pkl $pkl --scores $scores --tag $tag --variant vhd2 --n_e $ne2 --cfg cfg_vhd_vhd2.json --out-metrics "$R\vhd2_${tag}_metrics.json" --sel $sel --workers 6
  "=== $tag vhd3 ==="
  & $py vhd.py run --pkl $pkl --scores $scores --tag $tag --variant vhd3 --n_e 10 --cfg cfg_vhd_vhd3.json --out-metrics "$R\vhd3_${tag}_metrics.json" --sel $sel --workers 6
}

"##### [E11a] GTSQA seed 42 #####"
Run-VHD "gtsqa_s42" "$P\test.pkl" "$R\scores_full_gte_test_s42.pkl" "$R\sel_vhd_s42.pkl"

"##### [E11d] DeepSeek reader, GTSQA seed 42 #####"
foreach ($st in @("vhd2", "vhd3")) { foreach ($k in @(25, 50)) {
  "=== deepseek $st K=$k ==="
  & $py reader.py --pkl "$P\test.pkl" --sel "$R\sel_vhd_s42.pkl" --strategy $st --k $k --out "$R\readerD_${st}_${k}_r1.json" --workers 6 | Select-String "EM-Hits|tokens"
} }

"##### [E11a] GTSQA seeds 43, 44 #####"
Run-VHD "gtsqa_s43" "$P\test.pkl" "$R\scores_full_gte_test_s43.pkl" "$R\sel_vhd_s43.pkl"
Run-VHD "gtsqa_s44" "$P\test.pkl" "$R\scores_full_gte_test_s44.pkl" "$R\sel_vhd_s44.pkl"

"##### [E11c] CWQ seed 42 + DeepSeek reader #####"
Run-VHD "cwq_s42" "$P\cwq_test.pkl" "$R\scores_cwq_test_s42.pkl" "$R\sel_vhd_cwq_s42.pkl"
foreach ($st in @("vhd2", "vhd3")) {
  "=== deepseek cwq $st K=50 ==="
  & $py reader.py --pkl "$P\cwq_test.pkl" --sel "$R\sel_vhd_cwq_s42.pkl" --strategy $st --k 50 --out "$R\reader_cwq_${st}_50.json" --workers 6 | Select-String "EM-Hits|tokens"
}

"##### [E11c] WebQSP seed 42 #####"
Run-VHD "webqsp_s42" "$P\webqsp_test.pkl" "$R\scores_webqsp_test_s42.pkl" "$R\sel_vhd_webqsp_s42.pkl"

"##### [E11d] Qwen reader, GTSQA seed 42 #####"
$srv = Start-Process -FilePath "$rt\llama-server.exe" -ArgumentList "-m `"$m`" --port 8089 --host 127.0.0.1 -ngl 99 -c 12288 --parallel 3 --threads 8 --flash-attn on" -PassThru -WindowStyle Hidden
$ok = $false
for ($i = 0; $i -lt 60; $i++) { Start-Sleep -Seconds 3; try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:8089/health" -TimeoutSec 5; if ($h.status -eq "ok") { $ok = $true; break } } catch {} }
"server ready: $ok"
foreach ($st in @("vhd2", "vhd3")) { foreach ($k in @(25, 50)) {
  "=== qwen $st K=$k ==="
  & $py reader.py --pkl "$P\test.pkl" --sel "$R\sel_vhd_s42.pkl" --strategy $st --k $k --out "$R\readerQ_${st}_${k}.json" --workers 3 --model local --base-url "http://127.0.0.1:8089/v1" --api-key x --no-thinking-flag | Select-String "EM-Hits|tokens|jobs"
} }
Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue

"##### [E11c] CWQ seeds 43, 44 #####"
Run-VHD "cwq_s43" "$P\cwq_test.pkl" "$R\scores_cwq_test_s43.pkl" "$R\sel_vhd_cwq_s43.pkl"
Run-VHD "cwq_s44" "$P\cwq_test.pkl" "$R\scores_cwq_test_s44.pkl" "$R\sel_vhd_cwq_s44.pkl"

"##### [E11-analysis] #####"
& $py e11_analysis.py
"##### E11 DONE #####"

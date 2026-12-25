# Item 3 remainder: G-Retriever (dedupe fix) rerun, then official GNN-RAG ReaRev chain.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$env:HF_HUB_OFFLINE = "1"
$P = "D:\scsa_work\data\proc"; $E = "D:\scsa_work\data\emb_gte"; $R = "D:\scsa_work\runs"; $D = "D:\scsa_work\data\gnnrag_gtsqa"
Set-Location "C:\Users\user\scsa"
"##### [3b] G-Retriever official PCST, fixed dedupe #####"
& $py baseline_gretriever.py --pkl "$P\test.pkl" --emb-dir $E --scores "$R\scores_full_gte_test_s42.pkl" --out "$R\sel_gret_k3.pkl" --topk 3 --topk-e 3 --cost-e 0.5 | Select-String "mean selected|^== |K="
& $py baseline_gretriever.py --pkl "$P\test.pkl" --emb-dir $E --scores "$R\scores_full_gte_test_s42.pkl" --out "$R\sel_gret_k20.pkl" --topk 20 --topk-e 20 --cost-e 0.5 | Select-String "mean selected|^== |K="
"##### [3c-3] train ReaRev (official code, patched copy; local bge-small as the 'sbert' LM) #####"
Set-Location "D:\scsa_work\repos\GNN-RAG-main\gnn_gtsqa"
New-Item -ItemType Directory -Force "checkpoint\pretrain" | Out-Null
& $py main.py ReaRev --entity_dim 50 --num_epoch 30 --batch_size 8 --eval_every 2 --data_folder "$D\" --lm sbert --num_iter 2 --num_ins 3 --num_gnn 3 --relation_word_emb True --name gtsqa --experiment_name rearev_gtsqa --data_eff --test_batch_size 8 2>&1 | Select-String "Epoch|h1|f1|avg_|Error|Traceback|error|cases"
"##### [3c-4] evaluate on test with saved checkpoint #####"
Get-ChildItem checkpoint\pretrain | ForEach-Object { "$($_.Name) $($_.Length)" }
$ck = (Get-ChildItem checkpoint\pretrain -Filter "*.ckpt" | Sort-Object LastWriteTime -Descending | Select-Object -First 1).Name
"using checkpoint $ck"
& $py main.py ReaRev --entity_dim 50 --num_epoch 30 --batch_size 8 --eval_every 2 --data_folder "$D\" --lm sbert --num_iter 2 --num_ins 3 --num_gnn 3 --relation_word_emb True --name gtsqa --experiment_name rearev_gtsqa --data_eff --test_batch_size 8 --is_eval --load_experiment $ck 2>&1 | Select-String "avg_|Error|Traceback|error"
Get-ChildItem checkpoint\pretrain -Filter "*.info" | ForEach-Object { "$($_.Name) $($_.Length)" }
Set-Location "C:\Users\user\scsa"
"##### [3c-5] postprocess #####"
& $py gnnrag_postprocess.py --info "D:\scsa_work\repos\GNN-RAG-main\gnn_gtsqa\checkpoint\pretrain\rearev_gtsqa_test.info" --test-json "$D\test.json" --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s42.pkl" --out "$R\sel_gnnrag_official_m5.pkl" --top-m 5
"##### ITEM 3 REMAINDER DONE #####"

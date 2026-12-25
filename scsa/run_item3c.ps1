# Item 3c: official GNN-RAG (ReaRev) on GTSQA. Serial.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$env:HF_ENDPOINT = "https://hf-mirror.com"; $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$P = "D:\scsa_work\data\proc"; $S = "$P\shards"; $R = "D:\scsa_work\runs"; $D = "D:\scsa_work\data\gnnrag_gtsqa"
Set-Location "C:\Users\user\scsa"
"##### [3c-1] convert to GNN-RAG format (train subset 3000) #####"
& $py gnnrag_convert.py --train-pkls "$S\train_s00.pkl" "$S\train_s01.pkl" "$S\train_s02.pkl" --val "$P\val.pkl" --test "$P\test.pkl" --max-train 3000 --out-dir $D
"##### [3c-2] pre-download sbert tokenizer/model via mirror #####"
& $py -I -c "from huggingface_hub import snapshot_download; print(snapshot_download('sentence-transformers/all-MiniLM-L6-v2'))"
"##### [3c-3] train ReaRev (official code, patched copy) #####"
Set-Location "D:\scsa_work\repos\GNN-RAG-main\gnn_gtsqa"
New-Item -ItemType Directory -Force "checkpoint\pretrain" | Out-Null
& $py main.py ReaRev --entity_dim 50 --num_epoch 30 --batch_size 8 --eval_every 2 --data_folder "$D\" --lm sbert --num_iter 2 --num_ins 3 --num_gnn 3 --relation_word_emb True --name gtsqa --experiment_name rearev_gtsqa --data_eff --test_batch_size 8 2>&1 | Select-String "Epoch|h1|f1|avg_|Error|Traceback|error"
"##### [3c-4] evaluate on test with best checkpoint #####"
Get-ChildItem checkpoint\pretrain | Select-Object Name, Length
& $py main.py ReaRev --entity_dim 50 --num_epoch 30 --batch_size 8 --eval_every 2 --data_folder "$D\" --lm sbert --num_iter 2 --num_ins 3 --num_gnn 3 --relation_word_emb True --name gtsqa --experiment_name rearev_gtsqa --data_eff --test_batch_size 8 --is_eval --load_experiment rearev_gtsqa-final.ckpt 2>&1 | Select-String "avg_|Error|Traceback|error"
Get-ChildItem checkpoint\pretrain -Filter "*.info" | Select-Object Name, Length
Set-Location "C:\Users\user\scsa"
"##### [3c-5] postprocess #####"
& $py gnnrag_postprocess.py --info "D:\scsa_work\repos\GNN-RAG-main\gnn_gtsqa\checkpoint\pretrain\rearev_gtsqa_test.info" --test-json "$D\test.json" --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s42.pkl" --out "$R\sel_gnnrag_official_m5.pkl" --top-m 5
"##### ITEM 3C DONE #####"

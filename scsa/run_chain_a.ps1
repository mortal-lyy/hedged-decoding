# Chain A: hypothesis reranker pipeline (serial). Run from C:\Users\user\scsa
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$env:HF_HUB_OFFLINE = "1"
$P = "D:\scsa_work\data\proc"; $E = "D:\scsa_work\data\emb"; $R = "D:\scsa_work\runs"
Set-Location "C:\Users\user\scsa"
"##### [A1] embed rr_train labels #####"
& $py embed_cache.py --pkls "$P\rr_train.pkl" --out-dir $E --model "D:\scsa_work\models\bge-large-en-v1.5" --bs 512
"##### [A2] scorer inference on rr_train and val #####"
& $py retriever.py infer --pkl "$P\rr_train.pkl" --emb-dir $E --ckpt "$R\ret_gold_s42.pt" --out "$R\scores_rr_train_s42.pkl"
& $py retriever.py infer --pkl "$P\val.pkl" --emb-dir $E --ckpt "$R\ret_gold_s42.pt" --out "$R\scores_val_s42.pkl"
"##### [A3] build hypothesis features #####"
& $py hyp_rerank.py build --pkl "$P\rr_train.pkl" --scores "$R\scores_rr_train_s42.pkl" --emb-dir $E --out "$R\feats_rr_train.pkl"
& $py hyp_rerank.py build --pkl "$P\val.pkl" --scores "$R\scores_val_s42.pkl" --emb-dir $E --out "$R\feats_val.pkl"
& $py hyp_rerank.py build --pkl "$P\test.pkl" --scores "$R\scores_gold_s42.pkl" --emb-dir $E --out "$R\feats_test.pkl"
"##### [A4] train reranker #####"
& $py hyp_rerank.py train --feats "$R\feats_rr_train.pkl" --val-feats "$R\feats_val.pkl" --out "$R\rerank.pt" --epochs 30
"##### [A5] select on test #####"
& $py hyp_rerank.py select --feats "$R\feats_test.pkl" --pkl "$P\test.pkl" --ckpt "$R\rerank.pt" --scores "$R\scores_gold_s42.pkl" --ks 25 50 100 --tau 1.0 --out "$R\sel_hhr_s42.pkl"
"##### [A6] GNN-RAG-style baseline v2 (stable) #####"
& $py gnnrag_baseline.py train --train "$P\train.pkl" --val "$P\val.pkl" --emb-dir $E --out "$R\gnnrag_v2.pt" --epochs 5 --variant stable --lr 1e-3
& $py gnnrag_baseline.py infer --pkl "$P\test.pkl" --emb-dir $E --ckpt "$R\gnnrag_v2.pt" --scores "$R\scores_gold_s42.pkl" --ks 25 50 100 --top-m 5 --out "$R\sel_gnnrag_v2_m5.pkl"
"##### CHAIN A DONE #####"

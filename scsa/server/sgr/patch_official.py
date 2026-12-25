# -*- coding: utf-8 -*-
"""Create a patched copy of the OFFICIAL SubgraphRAG retrieve/ code for the server run (B3). Model, labels
(directed shortest paths), loss, optimiser, model selection (val triple_recall@100, patience 10) are untouched.
Every change is listed and printed:

  E1 emb.py            : read the same HF datasets (rmanluo/RoG-cwq, ml1996/webqsp) from local parquet files through a
                         lazy reader (env SGR_RAW_DIR) instead of datasets.load_dataset. Same rows, same order.
  E2 emb.py            : store the per-sample embeddings as float16 (float32 needs ~84 GB for CWQ train). They are cast
                         back to float32 before entering the model (S1).
  E3 gte_large_en.py   : model path from env GTE_PATH (local copy of Alibaba-NLP/gte-large-en-v1.5); if xformers is not
                         installed the two efficiency flags (unpad_inputs, use_memory_efficient_attention) are dropped
                         and long lists are encoded in chunks of 512 (padding is masked, so outputs are the same).
  R1 dataset/retriever : torch.load(..., mmap=True) for the embedding file, so several seeds share one copy in page cache.
  S1 setup.py          : .float() on q_emb / entity_embs / relation_embs.
  T1 train.py          : config file can be overridden with env SGR_CONFIG (one yaml per seed, parallel seeds).
  T2 train.py          : print validation metrics and training loss every epoch (official code only logs to wandb).

python patch_official.py --src $REPOS/SubgraphRAG-main/retrieve --dst $REPOS/SubgraphRAG-main/retrieve_srv
"""
import argparse, os, shutil

ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True)
a = ap.parse_args()
if os.path.exists(a.dst):
    raise SystemExit(f"{a.dst} exists (it holds processed data / checkpoints); remove it by hand to re-patch")
shutil.copytree(a.src, a.dst, ignore=shutil.ignore_patterns("__pycache__"))


def edit(rel, pairs, tag):
    p = os.path.join(a.dst, rel); s = open(p, encoding="utf-8").read()
    for old, new in pairs:
        assert s.count(old) == 1, (rel, old, s.count(old))
        s = s.replace(old, new)
    open(p, "w", encoding="utf-8").write(s); print(tag)


LAZY = '''
class LazyParquet:
    """Sequential, file-at-a-time view of the local parquet files of one split (same rows and order as the HF split)."""
    def __init__(self, split):
        import glob, pyarrow.parquet as pq
        self.pq = pq
        self.files = sorted(glob.glob(os.path.join(os.environ['SGR_RAW_DIR'], f'{split}-*.parquet')))
        assert self.files, (os.environ['SGR_RAW_DIR'], split)
        self.counts = [pq.ParquetFile(f).metadata.num_rows for f in self.files]
        self.cur = -1
    def __len__(self):
        return sum(self.counts)
    def __getitem__(self, i):
        k = 0
        while i >= self.counts[k]:
            i -= self.counts[k]; k += 1
        if k != self.cur:
            self.rows = self.pq.read_table(self.files[k]).to_pylist(); self.cur = k
        return self.rows[i]

def load_dataset(input_file, split):
    return LazyParquet(split)
'''
edit("emb.py", [
    ("from datasets import load_dataset\n", LAZY),
    ("            'q_emb': q_emb,\n            'entity_embs': entity_embs,\n            'relation_embs': relation_embs\n",
     "            'q_emb': q_emb.half(),\n            'entity_embs': entity_embs.half(),\n            'relation_embs': relation_embs.half()\n"),
], "E1 emb.py: local parquet reader | E2 emb.py: float16 storage")

edit(os.path.join("src", "model", "text_encoders", "gte_large_en.py"), [
    ("        model_path = 'Alibaba-NLP/gte-large-en-v1.5'\n", "        import os\n        model_path = os.environ.get('GTE_PATH', 'Alibaba-NLP/gte-large-en-v1.5')\n"),
    ("        self.model = AutoModel.from_pretrained(\n            model_path,\n            trust_remote_code=True,\n            unpad_inputs=True,\n            use_memory_efficient_attention=True).to(device)\n",
     "        try:\n            import xformers  # noqa\n            kw = dict(unpad_inputs=True, use_memory_efficient_attention=True)\n        except ImportError:\n            kw = dict()\n"
     "        print('gte flags', kw, flush=True)\n        self.chunk = None if kw else 512\n"
     "        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True, **kw).to(device).eval()\n"),
    ("        batch_dict = self.tokenizer(\n",
     "        if self.chunk and len(text_list) > self.chunk:\n            return torch.cat([self.embed(text_list[i:i + self.chunk]) for i in range(0, len(text_list), self.chunk)])\n"
     "        batch_dict = self.tokenizer(\n"),
], "E3 gte_large_en.py: local model path, xformers optional")

edit(os.path.join("src", "dataset", "retriever.py"), [
    ("        dict_file = torch.load(file_path)\n", "        dict_file = torch.load(file_path, mmap=True, weights_only=False)\n"),
    ("            return torch.load(save_file)\n", "            return torch.load(save_file, weights_only=False)\n"),
], "R1 dataset/retriever.py: mmap embeddings")

edit(os.path.join("src", "setup.py"), [
    ("    q_emb = q_emb.to(device)\n    entity_embs = entity_embs.to(device)\n    relation_embs = relation_embs.to(device)\n",
     "    q_emb = q_emb.to(device).float()\n    entity_embs = entity_embs.to(device).float()\n    relation_embs = relation_embs.to(device).float()\n"),
], "S1 setup.py: cast embeddings to float32")

edit("train.py", [
    ("    config_file = f'configs/retriever/{args.dataset}.yaml'\n", "    config_file = os.environ.get('SGR_CONFIG', f'configs/retriever/{args.dataset}.yaml')\n"),
    ("        target_val_metric = val_eval_dict['triple_recall@100']\n",
     "        target_val_metric = val_eval_dict['triple_recall@100']\n        print('EPOCH', epoch, 'val', {k: round(float(v), 4) for k, v in val_eval_dict.items()}, 'best', round(float(best_val_metric), 4), 'patient', num_patient_epochs, time.strftime('%H:%M:%S'), flush=True)\n"),
    ("        train_log_dict = train_epoch(device, train_loader, model, optimizer)\n",
     "        train_log_dict = train_epoch(device, train_loader, model, optimizer)\n        print('EPOCH', epoch, 'train', train_log_dict, flush=True)\n"),
], "T1 train.py: SGR_CONFIG | T2 train.py: per-epoch prints")

edit("inference.py", [("    cpt = torch.load(args.path, map_location='cpu')\n", "    cpt = torch.load(args.path, map_location='cpu', weights_only=False)\n")], "I1 inference.py: weights_only=False (torch 2.6+ default changed)")
print("patched copy at", a.dst)

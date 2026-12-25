"""Build a global text-embedding cache (fp16) for all entity/relation labels and questions in given record pickles.

Usage: python embed_cache.py --pkls test.pkl train.pkl --out-dir D:/scsa_work/data/emb --model D:/scsa_work/models/gte-large-en-v1.5
Output: {out_dir}/labels.json (list of strings), {out_dir}/emb.npy (N x D float16), {out_dir}/questions.json, {out_dir}/q_emb.npy
Incremental: existing cache is extended with new strings only.
"""
import argparse, json, os, pickle, re, time
import numpy as np
import torch

ID_SUFFIX = re.compile(r"\s*\((?:Q|P)\d+\)\s*$")


def clean(label):
    return ID_SUFFIX.sub("", label).strip() or label


def load_encoder(model_path, device, backend="st"):
    if backend == "hf":
        return HFEncoder(model_path, device)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_path, device=device, trust_remote_code=True)
    m.max_seq_length = 64
    return m


class HFEncoder:
    """Plain-transformers encoder with CLS pooling + L2 norm (matches gte-large-en-v1.5's pooling config)."""
    def __init__(self, path, device):
        from transformers import AutoTokenizer, AutoModel
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.float16).to(device).eval()
        self.device = device

    def encode(self, texts, batch_size=256, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False):
        outs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                b = self.tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=64, return_tensors="pt").to(self.device)
                o = self.model(**b).last_hidden_state[:, 0]
                outs.append(torch.nn.functional.normalize(o.float(), dim=-1).cpu())
        return torch.cat(outs).numpy()


def encode(model, texts, bs):
    out = model.encode(texts, batch_size=bs, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return out.astype(np.float16)


def append_rows(npy_path, new_rows):
    """Append rows to an existing .npy by streaming plain file writes (bounded memory: no memmap dirty pages,
    no full copies). new_rows may be a memmap."""
    if not os.path.exists(npy_path):
        np.save(npy_path, np.asarray(new_rows)); return
    old = np.load(npy_path, mmap_mode="r")
    tmp = npy_path + ".tmp.npy"
    total = old.shape[0] + new_rows.shape[0]
    with open(tmp, "wb") as f:
        np.lib.format.write_array_header_2_0(f, {"descr": np.lib.format.dtype_to_descr(old.dtype), "fortran_order": False, "shape": (total, old.shape[1])})
        step = 50000
        for i in range(0, old.shape[0], step):
            f.write(np.ascontiguousarray(old[i:i + step]).tobytes())
        for i in range(0, new_rows.shape[0], step):
            f.write(np.ascontiguousarray(new_rows[i:i + step]).astype(old.dtype).tobytes())
        f.flush(); os.fsync(f.fileno())
    del old
    os.replace(tmp, npy_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkls", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--backend", choices=["st", "hf"], default="st")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    lab_f, emb_f = os.path.join(args.out_dir, "labels.json"), os.path.join(args.out_dir, "emb.npy")
    q_f, qemb_f = os.path.join(args.out_dir, "questions.json"), os.path.join(args.out_dir, "q_emb.npy")
    labels = json.load(open(lab_f, encoding="utf-8")) if os.path.exists(lab_f) else []
    questions = json.load(open(q_f, encoding="utf-8")) if os.path.exists(q_f) else []
    known = set(labels)
    known_q = set(questions)
    new_labels, new_q = [], []
    t0 = time.time()
    for p in args.pkls:
        recs = pickle.load(open(p, "rb"))
        for r in recs:
            for s in r["ent_labels"]:
                if s not in known:
                    known.add(s); new_labels.append(s)
            for s in r["rel_labels"]:
                if s not in known:
                    known.add(s); new_labels.append(s)
            if r["question"] not in known_q:
                known_q.add(r["question"]); new_q.append(r["question"])
        del recs
        print(f"scanned {p}: new labels so far {len(new_labels)}, new questions {len(new_q)}, {time.time()-t0:.0f}s", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_encoder(args.model, device, args.backend)
    order = sorted(range(len(new_labels)), key=lambda i: len(new_labels[i]))
    texts = [clean(new_labels[i]) for i in order]
    chunk = 20000
    pend_e, pend_l = os.path.join(args.out_dir, "pending_new_emb.npy"), os.path.join(args.out_dir, "pending_new_labels.json")
    if os.path.exists(pend_e) and os.path.exists(pend_l):
        # recover from a previous run that embedded but failed to merge
        pl = json.load(open(pend_l, encoding="utf-8"))
        if pl == new_labels:
            print("recovering pending embeddings from disk", flush=True)
            new_emb = np.load(pend_e, mmap_mode="r"); parts = None
        else:
            parts = []
    else:
        parts = []
    if parts is not None:
        for i in range(0, len(texts), chunk):
            parts.append(encode(model, texts[i:i + chunk], args.bs))
            print(f"embedded {min(i+chunk, len(texts))}/{len(texts)} labels, {time.time()-t0:.0f}s", flush=True)
        if parts:
            new_emb = np.concatenate(parts, 0); del parts
            inv = np.empty(len(order), dtype=np.int64); inv[np.array(order)] = np.arange(len(order))
            new_emb = new_emb[inv]
            np.save(pend_e, new_emb); json.dump(new_labels, open(pend_l, "w", encoding="utf-8"))
        else:
            new_emb = None
    if new_emb is not None and len(new_labels):
        append_rows(emb_f, new_emb); del new_emb
        json.dump(labels + new_labels, open(lab_f, "w", encoding="utf-8"))
        os.remove(pend_e); os.remove(pend_l)
    if new_q:
        append_rows(qemb_f, encode(model, new_q, args.bs))
        json.dump(questions + new_q, open(q_f, "w", encoding="utf-8"))
    print("done", len(labels) + len(new_labels), "labels", len(questions) + len(new_q), "questions", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

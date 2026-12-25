"""E5: standard KGQA metrics (Hit, F1 as in RoG/GNN-RAG evaluation) over the FULL test set from reader JSONs.
Questions missing from the JSON count as wrong. Gold = answer labels in graph + raw answers_text (for questions whose
answers are not in the candidate graph).

python std_metrics.py --pkl cwq_test.pkl --jsons topk=reader_cwq_topk_50.json star=reader_cwq_star_50.json
"""
import argparse, json, pickle, re
import numpy as np

ID_SUFFIX = re.compile(r"\s*\((?:Q|P)\d+\)\s*$")


def norm(s):
    s = ID_SUFFIX.sub("", s).strip().lower(); s = re.sub(r"[^\w\s]", " ", s); s = re.sub(r"\b(the|a|an)\b", " ", s)
    return " ".join(s.split())


def pred_list(txt):
    fa = re.findall(r"\{(.*?)\}", txt)
    body = fa[-1] if fa else txt
    parts = re.split(r",|;|\n|\band\b|\bor\b", body)
    return [norm(p) for p in parts if norm(p)]


def hit(txt, golds):
    cr = txt.strip().replace(" ", "").lower(); fa = re.findall(r"\{(.*?)\}", cr)
    final = fa[-1] if fa and fa[-1] not in ("yes", "no") else cr
    for a in golds:
        ca = a.strip().replace(" ", "").lower()
        if ca and (final == ca or ca in final or final in ca):
            return 1.0
    return 0.0


def f1(txt, golds):
    P = set(pred_list(txt)); G = {norm(g) for g in golds if norm(g)}
    if not P or not G:
        return 0.0
    tp = sum(1 for p in P if any(p == g or p in g or g in p for g in G))
    prec = tp / len(P); rec = sum(1 for g in G if any(p == g or p in g or g in p for p in P)) / len(G)
    return 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--jsons", nargs="+", required=True); ap.add_argument("--runs-dir", default=r"D:\scsa_work\runs")
    args = ap.parse_args()
    recs = pickle.load(open(args.pkl, "rb"))
    print(f"{'strategy':14s} {'n_total':>7s} {'n_answered':>10s} {'Hit':>7s} {'F1':>7s} {'Hit(in-graph)':>14s} {'Hit(not-in-graph)':>18s}")
    rng = np.random.default_rng(0); store = {}
    for spec in args.jsons:
        name, path = spec.split("=", 1); J = {int(k): v for k, v in json.load(open(f"{args.runs_dir}\\{path}", encoding="utf-8")).items()}
        H, F, Hin, Hout = [], [], [], []
        for r in recs:
            golds = list(dict.fromkeys([ID_SUFFIX.sub("", r["ent_labels"][a]).strip() for a in r["answer_ids"]] + list(r.get("answers_text", []))))
            txt = J[r["id"]]["answer"] if r["id"] in J else ""
            hh = hit(txt, golds) if golds else 0.0; ff = f1(txt, golds) if golds else 0.0
            H.append(hh); F.append(ff); (Hin if r["answer_ids"] else Hout).append(hh)
        store[name] = np.array(H)
        print(f"{name:14s} {len(recs):7d} {sum(1 for r in recs if r['id'] in J):10d} {np.mean(H):7.3f} {np.mean(F):7.3f} {np.mean(Hin) if Hin else float('nan'):14.3f} {np.mean(Hout) if Hout else float('nan'):18.3f}")
    names = list(store)
    for i in range(1, len(names)):
        d = store[names[i]] - store[names[0]]; b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
        print(f"Hit {names[i]} - {names[0]}: {d.mean():+.4f} [{np.percentile(b,2.5):+.4f},{np.percentile(b,97.5):+.4f}]")


if __name__ == "__main__":
    main()

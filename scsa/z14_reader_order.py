# -*- coding: utf-8 -*-
"""S3.2: reader with the answer chain moved to the front of the evidence, for full test sets.

Same prompts and scoring as reader.py / z11; only the order of the triple lines changes
(selection order -> answer chain first, remaining lines in original order).

python z14_reader_order.py --pkl test.pkl --sel sel_lhdLretr_s42.pkl --strategy lhd --k 50 --out readerD_lhdL_50_start_s42.json
"""
import argparse, concurrent.futures as cf, json, os, pickle, time
import numpy as np
from openai import OpenAI

import z11_reader_interventions as rr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True); ap.add_argument("--sel", required=True)
    ap.add_argument("--strategy", required=True); ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="deepseek-v4-flash")
    args = ap.parse_args()
    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")
    recs = pickle.load(open(args.pkl, "rb")); sels = pickle.load(open(args.sel, "rb"))
    done = {}
    if os.path.exists(args.out):
        done = json.load(open(args.out, encoding="utf-8"))
    jobs = [r for r in recs if str(r["id"]) not in done and r["id"] in sels
            and (args.strategy, args.k) in sels[r["id"]]]
    print(f"jobs={len(jobs)} done={len(done)}", flush=True)

    def run(r):
        sel = list(sels[r["id"]][(args.strategy, args.k)])
        lines, block, mode = rr.build_lines(r, sel, "triples")
        ordered = rr.move_block(lines, block, "start")
        msgs = rr.prompt_of(r, "\n".join(ordered))
        txt, tok, err = rr.call_api(client, msgs, args.model)
        golds = list(dict.fromkeys([rr.clean(r["ent_labels"][a]) for a in r["answer_ids"]] + list(r.get("answers_text", []))))
        em = rr.exact_match(txt, golds) if not err else False
        return str(r["id"]), dict(answer=txt, em=em, gold=golds, test_type=r["test_type"],
                                  n_triples=len(sel), tokens=tok, chain_mode=mode, error=err)

    t0 = time.time()
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for n, (qid, res) in enumerate(ex.map(run, jobs)):
            done[qid] = res
            if n % 100 == 0:
                json.dump(done, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
                print(f"{n}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    json.dump(done, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    ems = [v["em"] for v in done.values()]
    errs = sum(1 for v in done.values() if v.get("error"))
    print(f"EM={np.mean(ems):.4f} n={len(ems)} errors={errs}")


if __name__ == "__main__":
    main()

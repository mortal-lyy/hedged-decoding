import gc
import multiprocessing as mp
import os
import json
from pathlib import Path
from verify import read,load,root,work,save,verify


def check(task):
    number,keys = task
    os.environ['RUN_LABEL'] = f'part{number:02d}_'
    return verify('1e6',len(keys),assigned=keys,shared=shared)


if __name__=='__main__':
    folder = root/'04_equivalence'
    keys = read(root/'01_reproduction/ids.json')
    assert len(keys)==len(set(keys))==200
    complete = {row['qid']:row for row in map(json.loads,(folder/'probe_gc_1e6_csr_pairs.jsonl').read_text().splitlines())}
    assert list(complete)==keys[:3] and not any(row['mismatches'] for row in complete.values())
    remaining = keys[3:]
    extra = Path(os.environ['X'])
    shared = (load(work/'data/proc/s1_1e6.pkl'),load(extra/'s1_scores_1e6.pkl'),load(extra/'s1_rank_1e6.pkl'))
    gc.collect()
    gc.freeze()
    gc.disable()
    jobs = [(number,remaining[number::32]) for number in range(32)]
    with mp.get_context('fork').Pool(8) as pool:
        for rows in pool.imap_unordered(check,jobs):
            for row in rows:
                assert row['qid'] not in complete and not row['mismatches']
                complete[row['qid']] = row
            print('verified',len(complete),flush=True)
    assert set(complete)==set(keys)
    with (folder/'parallel_1e6_csr_pairs.jsonl').open('x') as stream:
        for key in keys:
            stream.write(json.dumps(complete[key])+'\n')
    save(folder/'parallel_1e6_csr_summary.json',dict(n=len(complete),mismatches=[],workers=8,correctness_only=True))
    print('COMPLETE',len(complete),flush=True)

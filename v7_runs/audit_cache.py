import hashlib,json,os,pickle
from pathlib import Path
import numpy as np

proc,runs,ext,code=[Path(os.environ[key]) for key in ('P','R','X','SCSA_CODE')]
root=Path(__file__).resolve().parent
def load(filename):
    with filename.open('rb') as stream:
        return pickle.load(stream)

def check(tier,records,base,ids):
    score=load(runs/'scores_full_gte_test_s42.pkl' if tier=='orig' else ext/f's1_scores_{tier}.pkl')
    rank=load(runs/'rank/rank_test_s42.pkl' if tier=='orig' else ext/f's1_rank_{tier}.pkl')
    seen=set()
    for row in records:
        key=row['id']
        assert key not in seen
        seen.add(key)
        ref=base[key];size=len(ref['h']);edges=len(row['h'])
        assert all(np.array_equal(row[field][:size],ref[field]) for field in ('h','r','t','gold_mask'))
        assert all(len(row[field])==edges for field in ('h','r','t','gold_mask'))
        assert np.array_equal(row['seed_ids'],ref['seed_ids']) and row['gold_mask'].any() and not row['gold_mask'][size:].any()
        for field in ('h','r','t'):
            assert 0<=row[field].min() and row[field].max()<len(row['rel_labels' if field=='r' else 'ent_labels'])
        for mapping in (score,rank):
            assert len(mapping[key])==edges and np.isfinite(mapping[key]).all()
    print(tier,len(records),np.mean([len(row['h']) for row in records]))
    return [key for key in ids if key in seen]

base={row['id']:row for row in load(proc/'test.pkl')}
sample=load(proc/'test_sub400.pkl')
ids=[row['id'] for row in sample]
assert len(set(ids))==len(ids)==400
for tier in ('orig','1e5','1e6'):
    ids=check(tier,sample if tier=='orig' else load(proc/f's1_{tier}.pkl'),base,ids)
assert len(ids)==200
target=root/'ids.json'
if target.exists():assert ids==json.loads(target.read_text())
else:target.write_text(json.dumps(ids))
hashes={}
for filename in [code/name for name in ('assemble.py','lhd_train.py','lhd_build.py','vhd.py','lhd_oracle.py','reader.py','std_metrics.py')]+[runs/'lhd'/name for name in ('lhdL_s42.pt','lhdL_cwqF_s42.pt')]:
    with filename.open('rb') as stream:hashes[filename.name]=hashlib.file_digest(stream,'sha256').hexdigest()
(root/'code_manifest.json').write_text(json.dumps(hashes,indent=2))
if (root/'full').exists():
    prior=[row for part in range(4) for row in json.loads((ext/f's1_timing_1e6_s{part}.json').read_text())['per_q']]
    assert len(prior)==len(ids) and set(row['id'] for row in prior)==set(ids)
    differences=[]
    for row in prior:
        current=json.loads((root/'full'/('1e6_'+str(row['id'])+'.json')).read_text())
        for budget in ('25','50','100'):
            old=row['recall'+budget];new=current['lhd'][budget]['recall']
            if old!=new:differences.append(dict(qid=row['id'],budget=budget,old=old,current=new))
    (root/'old_million_comparison.json').write_text(json.dumps(differences,indent=2))
    print('million differences',differences)
print('DONE')

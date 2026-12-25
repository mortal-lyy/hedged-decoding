import gc, json, multiprocessing as mp, os, pickle, resource, sys, time
from pathlib import Path
import numpy as np
import torch
import lhd_build as build
import lhd_train as train
from assemble import fill

out = Path(__file__).resolve().parent
proc, runs, ext, weights = [Path(os.environ[key]) for key in ('P','R','X','L')]
ids = json.loads((out/'ids.json').read_text())
cfg = json.loads((out/'fixed_cfg_s42.json').read_text())
assert len(ids) == len(set(ids)) == 200
clock = time.perf_counter
budgets = [50,25,100]
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(42)
ck = torch.load(weights/'lhdL_s42.pt', map_location='cpu', weights_only=False)
assert ck['eps'] == 0.01 and not ck.get('drop_feats')
model = train.LHD(len(ck['mu']),len(ck['qmu']),ck['hid'],ck['use_temp'],ck.get('structured',False))
model.load_state_dict(ck['state'])
model.eval()
mu, sd, qmu, qsd = [torch.from_numpy(ck[key]) for key in ('mu','sd','qmu','qsd')]

def load(path):
    with path.open('rb') as stream:
        return pickle.load(stream)

def dataset(tier):
    original = tier == 'orig'
    recs = {rec['id']:rec for rec in load(proc/('test_sub400.pkl' if original else f's1_{tier}.pkl'))}
    scores = load(runs/'scores_full_gte_test_s42.pkl' if original else ext/f's1_scores_{tier}.pkl')
    rank = load(runs/'rank/rank_test_s42.pkl' if original else ext/f's1_rank_{tier}.pkl')
    return recs,scores,rank

def measure(rec,score,rank,method):
    key = rec['id']
    build._G.update(recs={key:rec}, scores={key:score},rank={key:rank} if method=='lhd' else None,n_prior=5)
    start = clock()
    feats = build.work((key,20))[1] if method != 'topk' else None
    built = clock() if feats else start
    tensor = train.tensorize(feats,'cpu') if method=='lhd' else None
    if tensor is not None:
        prob = model((tensor['X']-mu)/sd,(tensor['q']-qmu)/qsd,tensor['X'])[0]
    weighted = clock() if method=='lhd' else built
    core = train.order_from(prob,tensor['M'],tensor['U'],eps=ck['eps']) if tensor is not None else []
    result = {}
    for budget in budgets:
        if method=='fixed':
            core = train.fixed_order(feats,cfg[str(budget)])
            if budget==50:
                weighted = clock()
        selected = fill(core,score,budget)
        if budget==50:
            end = clock()
        assert len(set(selected))==len(selected)==min(budget,len(score)) and min(selected)>=0 and max(selected)<len(score)
        hits = int(rec['gold_mask'][selected].sum())
        result[str(budget)] = dict(hits=hits,selected=selected,recall=hits/int(rec['gold_mask'].sum()))
    result.update(build_ms=1000*(built-start),weight_ms=1000*(weighted-built),select_ms=1000*(end-weighted),total_ms=1000*(end-start),hyps=len(feats['hyps']) if feats else None)
    return result

@torch.inference_mode()
def trial(task):
    tier,key = task
    recs,scores,ranks = data[tier]
    rec,score,rank = recs[key],scores[key],ranks[key]
    count = len(score)
    assert len(rank)==len(rec['h'])==count and rec['gold_mask'].any()
    result = dict(tier=tier,qid=key,edges=count,gold=int(rec['gold_mask'].sum()),seed=42)
    codes = (rec['h'].astype('int64')*len(rec['rel_labels'])+rec['r'])*len(rec['ent_labels'])+rec['t']
    result['duplicate_triples'] = count-len(np.unique(codes))
    methods = ['topk','fixed','lhd']
    offset = ids.index(key)%3
    for method in methods[offset:]+methods[:offset]:
        result[method]=measure(rec,score,rank,method)
        if tier in refs and key in refs[tier]:
            for budget in budgets:
                prev=refs[tier][key].get((method,budget))
                if prev is not None:
                    result[method][str(budget)]['same_ids']=list(prev)==result[method][str(budget)]['selected']
                    result[method][str(budget)]['same_hits']=int(rec['gold_mask'][prev].sum())==result[method][str(budget)]['hits']
    result['rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    return result

def warmup():
    gc.disable()
    trial(('orig',ids[0]))

if __name__=='__main__':
    mode, workers = sys.argv[1],int(sys.argv[2])
    assert mode in ('smoke','full')
    refs = {'orig':load(weights/'sel_lhdL_s42.pkl'),'1e5':load(ext/'s1_sel_lhdL_1e5.pkl')}
    data={tier:dataset(tier) for tier in ('orig','1e5','1e6')}
    gc.collect();gc.freeze()
    dest=out/mode
    dest.mkdir(exist_ok=True)
    use=ids[:3] if mode=='smoke' else ids
    tasks=[(tier,key) for key in use for tier in data if not (dest/f'{tier}_{key}.json').exists()]
    print('start',mode,len(tasks),workers,flush=True)
    with mp.get_context('fork').Pool(workers,initializer=warmup) as pool:
        for index,row in enumerate(pool.imap_unordered(trial,tasks),1):
            tier,key=row['tier'],row['qid']
            path=dest/f'{tier}_{key}.json'
            temp=path.with_suffix('.part')
            temp.write_text(json.dumps(row,allow_nan=False,default=int));temp.replace(path)
            print(index,tier,key,row['duplicate_triples'],[round(row[m]['total_ms'],2) for m in ('topk','fixed','lhd')],round(row['rss_mib']),[(m,b) for m in ('fixed','lhd') for b in budgets if not row[m][str(b)].get('same_hits',True)],flush=True)
    print('DONE',mode,flush=True)

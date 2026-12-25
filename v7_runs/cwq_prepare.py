import itertools,json,os,pickle,gc
from pathlib import Path
import torch
import numpy as np
import lhd_build as build
import lhd_train as train
from lhd_oracle import GRID_K,GRID_M,GRID_T
from assemble import fill

out=Path(__file__).resolve().parent
proc,runs,weights=[Path(os.environ[key]) for key in ('P','R','L')]
def load(path):
    with path.open('rb') as stream:
        return pickle.load(stream)

def tune():
    validation=load(weights/'featsU_cwqF_val_s42.pkl')
    scores=load(runs/'scores_cwqF_val_s42.pkl')
    grid=[f'{count}|{limit}|{temp}' for count,limit,temp in itertools.product(GRID_K,GRID_M,GRID_T)]
    results={config:[] for config in grid}
    for key,features in validation.items():
        gold=set(features['gold'])
        if not gold:
            continue
        for config in grid:
            selected=fill(train.fixed_order(features,config),scores[key],50)
            results[config].append(len(gold.intersection(selected))/len(gold))
    means={config:np.mean(values) for config,values in results.items()}
    winner=max(sorted(grid),key=means.get)
    summary=dict(count=len(results[winner]),winner=winner,grid=means)
    (out/'cwq_validation.json').write_text(json.dumps(summary,indent=2))
    print('validation',len(results[winner]),winner,means[winner],flush=True)
    return winner

@torch.inference_mode()
def run():
    config=tune()
    data=load(proc/'cwq_test.pkl')
    scores=load(runs/'scores_cwqF_test_s42.pkl')
    rank=load(runs/'rank/rank_cwqF_test_s42.pkl')
    features=load(weights/'featsU_cwqF_test_s42.pkl')
    old=load(weights/'sel_lhdL_cwqF_s42.pkl')
    baseline=load(runs/'sel_cwqF_topk_s42.pkl')
    ck=torch.load(weights/'lhdL_cwqF_s42.pt',map_location='cpu',weights_only=False)
    assert ck['eps']==0.01 and not ck.get('drop_feats')
    net=train.LHD(len(ck['mu']),len(ck['qmu']),ck['hid'],ck['use_temp'],ck.get('structured',False))
    net.load_state_dict(ck['state']); net.eval()
    mu,sd,qmu,qsd=[torch.from_numpy(ck[key]) for key in ('mu','sd','qmu','qsd')]
    assert set(old)==set(baseline)==set(features)=={rec['id'] for rec in data if rec['gold_mask'].any()}
    assert len(data)==len(scores)==len(rank)==3531 and len(old)==2831
    build._G.update(recs={rec['id']:rec for rec in data},scores=scores,rank=rank,n_prior=5)
    gc.disable()
    output=[]
    differences=[]
    for index,rec in enumerate(data):
        key=rec['id']; score=scores[key]
        assert len(score)==len(rec['h'])==len(rank[key]) and np.isfinite(score).all() and np.isfinite(rank[key]).all()
        feats=features[key] if key in features else build.work((key,20))[1]
        tensor=train.tensorize(feats,'cpu')
        core=[]
        if tensor is not None:
            prob=net((tensor['X']-mu)/sd,(tensor['q']-qmu)/qsd,tensor['X'])[0]
            core=train.order_from(prob,tensor['M'],tensor['U'],eps=ck['eps'])
        chosen={'topk':fill([],score,50),'fixed':fill(train.fixed_order(feats,config),score,50),'lhd':fill(core,score,50)}
        if key in old:
            for method,source in [('lhd',old),('topk',baseline)]:
                reference=list(source[key][method,50])
                if chosen[method]!=reference:
                    differences.append([key,method,len(set(chosen[method])^set(reference))])
        gold=set(np.flatnonzero(rec['gold_mask']).tolist())
        assert gold==set(feats['gold'])
        support={edge for hyp in feats['hyps'] for edge in hyp['tids']}
        for selected in chosen.values():
            assert len(set(selected))==len(selected)==min(50,len(score)) and min(selected)>=0 and max(selected)<len(score)
        output.append(dict(qid=key,selected=chosen,gold=sorted(gold),present=bool(rec['answer_ids']),covered=len(gold&support)))
        if index%500==0: print(index,flush=True)
    print('differences vs full-train cache',len(differences),differences[:8])
    (out/'cwq_differences.json').write_text(json.dumps(differences,default=int))
    (out/'cwq_selection.json').write_text(json.dumps(output,default=int))
    path=[row for row in output if row['gold']]
    print('recalls',[(method,np.mean([len(set(row['selected'][method]).intersection(row['gold']))/len(row['gold']) for row in path])) for method in chosen]);print('DONE')

if __name__=='__main__':
    run()

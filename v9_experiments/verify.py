import gc, json, os, pickle, sys, time
from pathlib import Path
import numpy as np
import torch
from fixed import models, root, runs, work, read, load, save, budgets
import lhd_build as build
import lhd_train as train
from assemble import fill
from fast_decode import fixed, learned_features

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
checkpoint = torch.load(models/'lhdL_s42.pt', map_location='cpu', weights_only=False)
assert checkpoint['eps']==0.01 and not checkpoint.get('drop_feats')
network = train.LHD(len(checkpoint['mu']), len(checkpoint['qmu']), checkpoint['hid'], checkpoint['use_temp'], checkpoint.get('structured',False))
network.load_state_dict(checkpoint['state'])
network.eval()
mu, sd, qmu, qsd = [torch.from_numpy(checkpoint[key]) for key in ('mu','sd','qmu','qsd')]
config = read(root/'02_fixed/gtsqa_validation.json')['winner']
assert config == read(root/'02_fixed/gtsqa_validation.json')['stored']


@torch.inference_mode()
def order(features):
    tensor = train.tensorize(features, 'cpu')
    if tensor is None:
        return []
    probability = network((tensor['X']-mu)/sd, (tensor['q']-qmu)/qsd, tensor['X'])[0]
    return train.order_from(probability, tensor['M'], tensor['U'], eps=checkpoint['eps'])


def same_features(left, right):
    if not np.array_equal(left['qfeats'], right['qfeats']) or len(left['hyps']) != len(right['hyps']):
        return False
    for first, second in zip(left['hyps'], right['hyps']):
        if any(first[key] != second[key] for key in ('z','a','tids')) or not np.array_equal(first['feats'],second['feats']):
            return False
    return True


def verify(tier, count, paired=False, assigned=None, shared=None):
    version = int(os.getenv('DECODE_VERSION','3'))
    assert version in (3,4)
    validation = tier=='validation'
    proc = work/'data/proc'
    if shared is not None:
        records,scores,ranks = shared
    elif tier in ('validation','orig'):
        records = load(proc/('hardval.pkl' if validation else 'test_sub400.pkl'))
        scores = load((root/'scores_hardval_s42.pkl' if (root/'scores_hardval_s42.pkl').exists() else runs/'scores_hardval_s42.pkl') if validation else runs/'scores_full_gte_test_s42.pkl')
        ranks = load((root/'rank_hardval_s42.pkl' if (root/'rank_hardval_s42.pkl').exists() else runs/'rank/rank_hardval_s42.pkl') if validation else runs/'rank/rank_test_s42.pkl')
    else:
        assert tier in ('1e5','1e6')
        extra = Path(os.environ['X'])
        records = load(proc/f's1_{tier}.pkl')
        scores = load(extra/f's1_scores_{tier}.pkl')
        ranks = load(extra/f's1_rank_{tier}.pkl')
    data = {record['id']:record for record in records}
    gc.collect()
    gc.freeze()
    ids = list(data) if validation else read(root/'01_reproduction/ids.json')
    if assigned is not None:
        ids = assigned
    rows = []
    folder = root/'04_equivalence'
    folder.mkdir(exist_ok=True)
    label = tier + ('_local' if paired else '') + ('_csr' if version==4 else '')
    label = os.getenv('RUN_LABEL','') + label
    isolated = os.getenv('RUN_LABEL')=='isolated_'
    if isolated:
        gc.disable()
    with (folder/f'{label}_pairs.jsonl').open('w') as stream:
        for index, key in enumerate(ids[:count]):
            record = data[key]
            public = {name:record[name] for name in ('h','t','r','seed_ids','ent_labels')}
            score, rank = scores[key], ranks[key]
            assert len(score)==len(rank)==len(record['h']) and np.isfinite(score).all() and np.isfinite(rank).all()
            build._G.update(recs={key:record},scores={key:score},rank=None,n_prior=5)
            row = dict(qid=key,edges=len(score),mismatches=[],times_ms={})
            archived = None if validation or paired else read(root/'01_reproduction/full'/f'{tier}_{key}.json')
            variants = ['base_fixed','fast_fixed','base_learned','opt1','opt2','opt3'] if validation else ['fast_fixed','opt3']
            if paired:
                variants = ['base_fixed','fast_fixed','base_learned','opt3']
            offset=index%len(variants)
            selected, feats = {}, {}
            for variant in variants[offset:]+variants[:offset]:
                build._G['rank'] = {key:rank} if variant=='base_learned' else None
                start = time.perf_counter()
                if variant=='fast_fixed':
                    result = fixed(public, score, config['50'], 50, version)
                elif variant=='base_fixed':
                    features = build.work((key,20))[1]
                    result = fill(train.fixed_order(features,config['50']),score,50)
                else:
                    features = build.work((key,20))[1] if variant=='base_learned' else learned_features(public,score,rank,version if variant=='opt3' else int(variant[-1]))
                    core = order(features)
                    result = fill(core,score,50)
                row['times_ms'][variant] = (time.perf_counter()-start)*1000
                if variant not in ('base_fixed','fast_fixed'):
                    feats[variant] = features
                selected[variant,50] = list(result)
                for budget in (25,100):
                    if variant=='fast_fixed':
                        result = fixed(public,score,config[str(budget)],budget,version)
                    elif variant=='base_fixed':
                        result = fill(train.fixed_order(features,config[str(budget)]),score,budget)
                    else:
                        result = fill(core,score,budget)
                    selected[variant,budget] = list(result)
            if validation or paired:
                for variant in (['opt3'] if paired else ['opt1','opt2','opt3']):
                    if not same_features(feats['base_learned'], feats[variant]):
                        row['mismatches'].append([variant,'features'])
                for variant in (['opt3','fast_fixed'] if paired else ['opt1','opt2','opt3','fast_fixed']):
                    for budget in budgets:
                        original = 'base_fixed' if variant=='fast_fixed' else 'base_learned'
                        if selected[variant,budget] != selected[original,budget]:
                            row['mismatches'].append([variant,budget])
            else:
                assert archived['edges']==len(score) and archived['gold']==int(record['gold_mask'].sum())
                for budget in budgets:
                    for name, chosen in [('topk',fill([],score,budget)),('fixed',selected['fast_fixed',budget]),('lhd',selected['opt3',budget])]:
                        previous = archived[name][str(budget)]
                        if list(chosen)!=previous['selected'] or int(record['gold_mask'][chosen].sum())!=previous['hits']:
                            row['mismatches'].append([name,budget])
            if version==4:
                row['times_ms']['opt4']=row['times_ms'].pop('opt3')
            rows.append(row)
            stream.write(json.dumps(row,default=int)+'\n');stream.flush()
            if index%20==0 or row['mismatches']:
                print(tier,index+1,key,row['mismatches'],flush=True)
    timings={name:np.array([row['times_ms'][name] for row in rows[1:]]) for name in rows[0]['times_ms']}
    summary=dict(n=len(rows), mismatches=[row for row in rows if row['mismatches']], mean_ms={name:float(values.mean()) for name,values in timings.items()},warmup_excluded=1)
    if isolated:
        gc.enable()
        summary['gc_during_timing'] = False
        summary['median_ms'] = {name:float(np.median(values)) for name,values in timings.items()}
        summary['p95_ms'] = {name:float(np.percentile(values,95)) for name,values in timings.items()}
    save(folder/f'{label}_summary.json',summary)
    print(tier,summary['n'],len(summary['mismatches']),summary['mean_ms'],flush=True)
    assert not summary['mismatches']
    return rows


if __name__ == '__main__':
    for argument in sys.argv[1:]:
        tier, count = argument.split(':')
        verify(tier.removesuffix('_local'),int(count),tier.endswith('_local'))

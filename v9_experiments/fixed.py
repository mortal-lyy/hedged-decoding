import csv, json, os, pickle, sys
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, os.getenv('SCSA_CODE', str(root.parent / 'scsa')))
from assemble import fill
from lhd_train import fixed_order

work = Path(os.getenv('SCSA_WORK', 'D:/scsa_work'))
runs = work / 'runs'
models = runs / 'lhd'
out = root / '02_fixed'
out.mkdir(exist_ok=True)
budgets = (25, 50, 100)


def load(path):
    with path.open('rb') as stream:
        return pickle.load(stream)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path, obj):
    path.write_text(json.dumps(obj, default=int, allow_nan=False, indent=2), encoding='utf8')


def run(dataset):
    web = dataset == 'webqsp'
    tag = '_webqsp' if web else ''
    cfg = read(models / f'fixed_cfg{tag}_s42.json')
    grid_path = models/'grid/grid_webqsp_val_s42.json' if web else runs/'lhd_oracle_hardval_s42.json'
    grid = read(grid_path)['per_question']
    assert len(grid) == (234 if web else 400)
    configs = sorted({entry.rsplit('|',1)[0] for entry in next(iter(grid.values()))['grid']})
    assert len(configs) == 48
    means = {str(budget): {key: float(np.mean([item['grid'][f'{key}|{budget}'] for item in grid.values()])) for key in configs} for budget in budgets}
    winner = {key: max(values, key=values.get) for key,values in means.items()}
    print(dataset, 'validation', len(grid), 'winner', winner, 'stored', cfg, flush=True)
    save(out / f'{dataset}_validation.json', dict(n=len(grid), grid=means, winner=winner, stored=cfg))
    assert cfg == winner
    records = load(work/'data/proc'/('webqsp_test.pkl' if web else 'test.pkl'))
    scores = load(runs/('scores_webqsp_test_s42.pkl' if web else 'scores_full_gte_test_s42.pkl'))
    features = load(models/'feats_webqsp_test_all_s42.pkl' if web else runs/'lhd_feats_test_s42.pkl')
    old = load(models / f'sel_lhdL{tag}_s42.pkl')
    learned = load(models/'sel_lhdL_webqsp_all_s42.pkl') if web else old
    assert len(records) == len(scores) == (1639 if web else 1622)
    assert len(set(record['id'] for record in records)) == len(records)
    rows, outputs, differences = [], [], []
    for record in records:
        key = record['id']
        score = scores[key]
        gold = record['gold_mask']
        assert len(score) == len(record['h']) == len(gold) and np.isfinite(score).all()
        features_row = features.get(key)
        if features_row is None:
            assert not len(score) and not record['seed_ids']
        else:
            assert features_row['gold'] == np.flatnonzero(gold).tolist() and features_row['n_edges'] == len(score)
            assert all(len(hyp['feats']) == 19 for hyp in features_row['hyps'])
        data = dict(qid=key, edges=len(score), gold=int(gold.sum()), seeds=len(record['seed_ids']), selections={})
        for budget in budgets:
            core = fixed_order(features_row, cfg[str(budget)]) if features_row else []
            chosen = dict(topk=fill([],score,budget), fixed=fill(core,score,budget), learned=learned[key]['lhd',budget] if len(score) else [])
            data['selections'][budget] = chosen
            if key in old and ('fixed',budget) in old[key] and list(old[key]['fixed',budget]) != list(chosen['fixed']):
                differences.append((key,budget))
            for method, selected in chosen.items():
                assert len(set(selected)) == len(selected) == min(budget,len(score))
                assert all(0 <= index < len(score) for index in selected)
                hits = int(gold[selected].sum()) if selected else 0
                rows.append(dict(qid=key,budget=budget,method=method,hits=hits,gold=data['gold'],recall=hits/data['gold'] if data['gold'] else None,filled=max(0,len(selected)-len(core)) if method=='fixed' else None))
        outputs.append(data)
    with (out/f'{dataset}_selections.jsonl').open('w',encoding='utf8') as stream:
        for data in outputs:
            stream.write(json.dumps(data,default=int,allow_nan=False)+'\n')
    with (out/f'{dataset}_per_query.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    save(out/f'{dataset}_previous_fixed_differences.json', differences)
    result = []
    for budget in budgets:
        metrics = {method: np.array([row['recall'] for row in rows if row['budget']==budget and row['method']==method and row['gold']]) for method in ('topk','fixed','learned')}
        diff = metrics['learned'] - metrics['fixed']
        assert len(diff)==(1554 if web else 1622)
        samples = np.random.default_rng(42).choice(diff,(2000,len(diff))).mean(1)
        result.append(dict(dataset=dataset,budget=budget,n=len(diff),**{name:float(values.mean()) for name,values in metrics.items()},delta=float(diff.mean()),ci=np.quantile(samples,[.025,.975]).tolist()))
    print(result,'differences vs historical Fixed',len(differences),flush=True)
    save(out/f'{dataset}_summary.json', result)


if __name__=='__main__':
    for name in sys.argv[1:] or ('gtsqa','webqsp'):
        run(name)

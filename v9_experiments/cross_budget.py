import csv
import json
import sys
from pathlib import Path
import numpy as np

folder = Path(sys.argv[1])
metrics = {}
for path in folder.glob('gtsqa_*_answers.csv'):
    budget = int(path.name.split('_')[1])
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = (budget,row['method'])
            metrics.setdefault(key,{})[int(row['qid'])] = (float(row['hit']),float(row['tokens']))
results = {}
for first,second in [((25,'learned'),(50,'fixed')),((50,'learned'),(25,'learned')),((25,'learned'),(100,'fixed')),((100,'learned'),(50,'learned'))]:
    if first not in metrics or second not in metrics:
        continue
    keys = sorted(metrics[first])
    assert len(keys)==1622 and keys==sorted(metrics[second])
    left,right = [np.array([metrics[key][qid] for qid in keys]) for key in (first,second)]
    differences = left[:,0]-right[:,0]
    pairs = np.random.default_rng(42).integers(len(keys),size=(2000,len(keys)))
    bounds = np.quantile(differences[pairs].mean(axis=1),[.025,.975])
    results[f'{first}-{second}'] = dict(n=len(keys),delta=float(differences.mean()),ci=bounds.tolist(),wins=int(sum(differences>0)),losses=int(sum(differences<0)),mean_tokens=[float(left[:,1].mean()),float(right[:,1].mean())])
print(results)
(folder/'cross_budget.json').write_text(json.dumps(results,indent=2))

import json
from pathlib import Path
import numpy as np
from audit_online import references

root=Path(__file__).resolve().parent
folder=root/'09_budget_v9'
archive=root/'server_online_final'
keys=json.loads((archive/'01_reproduction/ids.json').read_text())
gold=references(keys)
summary={}
for cap in (15000,100000,1000000):
    files=sorted(folder.glob(f'budget_{cap}_*.jsonl'))
    if len(files)!=5:
        print('waiting',cap,len(files))
        continue
    rows=[json.loads(line) for file in files for line in file.read_text().splitlines()]
    assert len(rows)==200 and set(row['key'] for row in rows)==set(keys)
    data={row['key']:row for row in rows}
    for key,row in data.items():
        assert row['edges']==cap and set(map(tuple,row['gold']))==gold[key]
    old=archive/f'06_online_results/formal_{cap}.jsonl'
    changes=0
    for line in old.read_text().splitlines():
        prior=json.loads(line)
        row=data[prior['key']]
        assert prior['digest']==row['digest'] and prior['hits']==row['hits'][prior['method']]['50']
        changes+=set(map(tuple,prior['triples']))!=set(map(tuple,row['outputs'][prior['method']]['50']))
    print('R50 changed sets vs 1800 responses',changes)
    results={}
    for method in ('topk','fixed','learned'):
        values=[]
        for key in keys:
            row=data[key]
            scores=[]
            for budget in ('25','50','100'):
                triples=row['outputs'][method][budget]
                selected=set(map(tuple,triples))
                assert len(selected)==len(triples)==int(budget)
                hits=len(selected & gold[key])
                assert hits==row['hits'][method][budget]
                scores.append(hits/len(gold[key]))
            values.append(scores)
        results[method]=np.array(values)
    summary[cap]={name:values.mean(axis=0).tolist() for name,values in results.items()}
    print(cap,summary[cap])
    for first,second in [('fixed','topk'),('learned','topk'),('learned','fixed')]:
        diff=results[first]-results[second]
        print(first,second,'W/L', (diff>0).sum(axis=0),(diff<0).sum(axis=0))
if len(summary)==3:
    (folder/'online_recall.json').write_text(json.dumps(summary,indent=2))

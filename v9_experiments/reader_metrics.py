import csv
import re
import numpy as np
from fixed import read,root,save
from std_metrics import hit,f1

methods = ('topk','fixed','learned')
output = root/'07_statistics'
output.mkdir(exist_ok=True)


def evaluate(dataset,budget):
    tag = f'{dataset}_{budget}'
    answers = root/'answers'/tag
    labels = read(root/'02_fixed'/f'{dataset}_reader_labels.json')
    manifest = read(root/'02_fixed'/f'{dataset}_reader_manifest.json')
    index = {(row['qid'],row['method']):row for row in manifest if row['budget']==budget}
    if len(list(answers.glob('*.json')))!=len(index):
        print('PENDING',tag)
        return
    with (root/'02_fixed'/f'{dataset}_per_query.csv').open() as stream:
        paths = {int(row['qid']) for row in csv.DictReader(stream) if int(row['gold'])>0}
    rows = []
    for label in labels:
        key = label['qid']
        gold = label['answers']
        for method in methods:
            result = read(answers/f'{key}_{method}.json')
            assert all(result[name]==value for name,value in index[key,method].items())
            text = result['answer'].strip()
            braces = re.findall(r'\{(.*?)\}',text,re.S)
            valid = bool(text and (not braces or braces[-1].strip()))
            rows.append(dict(qid=key,method=method,present=label['present'],labeled=bool(gold),path=key in paths,empty=not valid,tokens=result['tokens'],hit=hit(text,gold) if valid and gold else 0.,f1=f1(text,gold) if valid and gold else 0.))
    with (output/f'{tag}_answers.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for group in ('all','path','labeled','present','absent'):
        selected = [row for row in rows if group=='all' or (not row['present'] if group=='absent' else row[group])]
        if not selected:
            continue
        samples = {method:[row for row in selected if row['method']==method] for method in methods}
        count = len(samples['topk'])
        stats = dict(n=count)
        for method,part in samples.items():
            assert [row['qid'] for row in part]==[row['qid'] for row in samples['topk']]
            stats[method] = {metric:float(np.mean([row[metric] for row in part])) for metric in ('hit','f1','tokens')}
            stats[method]['empty'] = sum(row['empty'] for row in part)
        indices = np.random.default_rng(42).integers(count,size=(2000,count))
        for higher,lower in [('learned','fixed'),('fixed','topk'),('learned','topk')]:
            for metric in ('hit','f1'):
                diff = np.array([first[metric]-second[metric] for first,second in zip(samples[higher],samples[lower])])
                stats[f'{higher}-{lower}_{metric}'] = [float(diff.mean()),*np.quantile(diff[indices].mean(axis=1),[.025,.975]).tolist()]
        summary[group] = stats
    save(output/f'{tag}_metrics.json',summary)
    print(tag,summary['all'],flush=True)


for dataset,budget in [('gtsqa',50),('webqsp',50),('gtsqa',25),('gtsqa',100)]:
    evaluate(dataset,budget)

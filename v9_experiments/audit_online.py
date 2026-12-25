import csv
import json
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np


def identifier(label):
    return re.search(r'\(([QP]\d+)\)\s*$',label).group(1)


def references(ids):
    data = Path(os.environ.get('SCSA_WORK','D:/scsa_work'))/'data/proc/test_sub400.pkl'
    with data.open('rb') as stream:
        records = pickle.load(stream)
    answers = {}
    for record in records:
        if record['id'] not in ids:
            continue
        entities,relations = record['ent_labels'],record['rel_labels']
        gold = set()
        for index in np.flatnonzero(record['gold_mask']):
            gold.add((identifier(entities[record['h'][index]]),identifier(relations[record['r'][index]]),identifier(entities[record['t'][index]])))
        assert len(gold)==int(record['gold_mask'].sum())>0
        answers[record['id']] = gold
    assert set(answers)==set(ids) and len(answers)==200 and sum(map(len,answers.values()))==576
    return answers


def audit(folder,cap,schedule,gold):
    warmups = list(folder.glob(f'warm_{cap}_*.jsonl'))
    assert len(warmups)==1, ('review restarted rounds',warmups)
    warm = list(map(json.loads,warmups[0].read_text().splitlines()))
    assert len(warm)==60 and all(row['success'] and not row['formal'] for row in warm)
    assert [[row[name] for name in ('cap','phase','key','method')] for row in warm]==[item for item in schedule if item[0]==cap and item[1]==0]
    raw = folder/f'formal_{cap}.jsonl'
    rows = list(map(json.loads,raw.read_text().splitlines()))
    expected = [item for item in schedule if item[0]==cap and item[1]>0]
    assert len(rows)==1800 and [[row[name] for name in ('cap','phase','key','method')] for row in rows]==expected
    summary = json.loads((folder/f'summary_{cap}.json').read_text())
    digests = {}
    for row in rows:
        key = row['key']
        assert row['success'] and row['formal'] and row['indexed'] and row['decoder_version']==4
        assert row['client_ms']>0 and np.isfinite(row['client_ms']) and 0<row['edges']<=cap
        assert (row['digest'],row['edges'])==digests.setdefault(key,(row['digest'],row['edges']))
        returned = set(map(tuple,row['triples']))
        assert len(returned)==len(row['triples'])==min(50,row['edges'])
        hits = len(gold[key] & returned)
        assert row['gold']==len(gold[key]) and hits==row['hits'] and hits/len(gold[key])==row['recall']
    assert set(digests)==set(gold)
    by_method = {}
    output = []
    for method in ('topk','fixed','learned'):
        part = [row for row in rows if row['method']==method]
        assert len(part)==600
        groups = {key:[row for row in part if row['key']==key] for key in sorted(gold)}
        assert all([row['phase'] for row in group]==[1,2,3] for group in groups.values())
        by_method[method] = np.array([np.mean([row['recall'] for row in group]) for group in groups.values()])
        latency = [row['client_ms'] for row in part]
        metrics = dict(mean_edges=float(np.mean([row['edges'] for row in part])),recall=float(by_method[method].mean()),p50_ms=float(np.median(latency)),p95_ms=float(np.quantile(latency,.95)))
        for name,value in metrics.items():
            assert np.isclose(value,summary[method][name],rtol=1e-10,atol=1e-10)
        changed = sum(len({tuple(map(tuple,row['triples'])) for row in group})>1 for group in groups.values())
        assert changed==summary[method]['changed_lists']
        output.append(dict(cap=cap,method=method,n=len(part),**metrics,changed=changed,peak_mib=max(row['peak_mib'] for row in part),rss_mib=max(row['rss_mib'] for row in part)))
    pairs = np.random.default_rng(42).integers(200,size=(2000,200))
    contrasts = []
    for method,baseline in [('learned','topk'),('learned','fixed'),('fixed','topk')]:
        difference = by_method[method]-by_method[baseline]
        bounds = np.percentile(difference[pairs].mean(axis=1),[2.5,97.5])
        contrasts.append(dict(cap=cap,method=method,baseline=baseline,delta=float(difference.mean()),lower=float(bounds[0]),upper=float(bounds[1]),wins=int(sum(difference>0)),losses=int(sum(difference<0))))
        print(cap,method,'minus',baseline,float(difference.mean()),bounds)
    (folder/f'paired_{cap}.json').write_text(json.dumps(contrasts,indent=2))
    return output


def audit_decoder(folder,ids):
    results = []
    for tier in ('orig','1e5','1e6'):
        prefix = f'isolated_{tier}_local_csr'
        path = folder/f'{prefix}_pairs.jsonl'
        summary = json.loads((folder/f'{prefix}_summary.json').read_text())
        rows = list(map(json.loads,path.read_text().splitlines()))
        assert [row['qid'] for row in rows]==ids and summary['n']==len(rows)==200
        assert not summary['mismatches'] and not any(row['mismatches'] for row in rows)
        assert summary['warmup_excluded']==1 and not summary['gc_during_timing']
        for method,before,after in [('fixed','base_fixed','fast_fixed'),('learned','base_learned','opt4')]:
            metrics = dict(tier=tier,method=method,mean_edges=float(np.mean([row['edges'] for row in rows])),n=199)
            for name,variant in [('base',before),('fast',after)]:
                times = np.array([row['times_ms'][variant] for row in rows[1:]])
                assert np.isfinite(times).all() and np.all(times>0)
                for measure,value in [('mean_ms',times.mean()),('median_ms',np.median(times)),('p95_ms',np.percentile(times,95))]:
                    assert np.isclose(summary[measure][variant],value,rtol=1e-10,atol=1e-10)
                    metrics[f'{name}_{measure}'] = float(value)
            metrics['speedup'] = metrics['base_mean_ms']/metrics['fast_mean_ms']
            results.append(metrics)
    with (folder/'decoder_audit.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__=='__main__':
    root = Path(__file__).resolve().parent
    folder = Path(sys.argv[1])
    schedule = json.loads((root/'server_reader_complete/05_online_service/schedule.json').read_text())
    ids = json.loads((root/'01_reproduction/ids.json').read_text())
    gold = references(ids)
    print('reference audit',len(gold),sum(map(len,gold.values())),len(schedule))
    if '--references-only' not in sys.argv:
        audit_decoder(folder.parent/'04_equivalence',ids)
        rows = []
        for cap in (15000,100000,1000000):
            rows.extend(audit(folder,cap,schedule,gold))
        failures = folder/'failures.jsonl'
        print('recorded failures',len(failures.read_text().splitlines()) if failures.exists() else 0)
        with (folder/'independent_audit.csv').open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

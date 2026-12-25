import csv,json,os,pickle,sys,re
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
methods=['topk','fixed','lhd']
tiers=['orig','1e5','1e6']
budgets=['25','50','100']
def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def store(filename,rows):
    with (root/filename).open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def compare(first,second):
    delta=np.array(first,dtype=float)-np.array(second,dtype=float)
    rng=np.random.default_rng(42)
    resampled=rng.choice(delta,(2000,len(delta)),replace=True).mean(1)
    return dict(diff=delta.mean(),low=np.quantile(resampled,0.025),high=np.quantile(resampled,0.975),wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum()))

def scale():
    ids=read(root/'ids.json');assert len(ids)==len(set(ids))==200
    folder=root/'full'
    assert {path.stem for path in folder.glob('*.json')}=={f'{tier}_{key}' for tier in tiers for key in ids}
    summary=[]; raw=[]; paired=[]; references={}; differences=[]
    for tier in tiers:
        rows=[read(folder/f'{tier}_{key}.json') for key in ids]
        for key,row in zip(ids,rows):
            assert row['qid']==key and row['tier']==tier and row['seed']==42
            assert row['gold']==references.setdefault(key,row['gold'])>0
            assert row['duplicate_triples']==0,(key,tier,row['duplicate_triples'])
        for method in methods:
            item=dict(tier=tier,method=method,n=len(rows),edges=np.mean([row['edges'] for row in rows]))
            for budget in budgets:
                values=[]
                for row in rows:
                    outcome=row[method][budget];chosen=outcome['selected']
                    assert len(chosen)==len(set(chosen))==min(int(budget),row['edges']) and 0<=min(chosen)<=max(chosen)<row['edges']
                    assert outcome['recall']==outcome['hits']/row['gold'] and 0<=outcome['recall']<=1
                    if not outcome.get('same_ids',True):differences.append((tier,row['qid'],method,budget,outcome['same_hits']))
                    values.append(outcome['recall'])
                    raw.append(dict(tier=tier,qid=row['qid'],edges=row['edges'],method=method,seed=42,budget=budget,gold=row['gold'],hits=outcome['hits'],recall=outcome['recall'],total_ms=row[method]['total_ms'] if budget=='50' else ''))
                item['rec'+budget]=np.mean(values)
                if method!='lhd':
                    paired.append(dict(tier=tier,budget=budget,baseline=method,**compare([row['lhd'][budget]['recall'] for row in rows],values)))
            for stage in ('build_ms','weight_ms','select_ms','total_ms'):
                times=np.array([row[method][stage] for row in rows]);assert np.isfinite(times).all() and times.min()>=0
                for metric,value in [('mean',times.mean()),('median',np.median(times)),('p95',np.percentile(times,95))]:
                    item[stage+'_'+metric]=value if times.max()>0 else ''
            summary.append(item)
    assert len(raw)==5400
    store('scale_summary.csv',summary);store('scale_per_query.csv',raw);store('scale_pairs.csv',paired)
    print('historical ID differences',len(differences),'hit differences',sum(not diff[-1] for diff in differences))
    (root/'scale_differences.json').write_text(json.dumps(differences))
    for item in summary:print(item['tier'],item['method'],*[round(item[field],5) for field in ('edges','rec25','rec50','rec100','total_ms_mean','total_ms_p95')])
    for item in paired:
        if item['budget']=='50':print(item)

def cwq():
    from std_metrics import hit,f1,ID_SUFFIX
    with (Path(os.environ['P'])/'cwq_test.pkl').open('rb') as stream:
        data={rec['id']:rec for rec in pickle.load(stream)}
    selection=read(root/'cwq_selection.json')
    rows=[];summary=[];paired=[]
    assert len(data)==len(selection)==len(set(row['qid'] for row in selection))==3531
    assert len(list((root/'cwq_answers').glob('*.json')))==10593
    for row in selection:
        key=row['qid'];rec=data[key]
        gold=list(dict.fromkeys([ID_SUFFIX.sub('',rec['ent_labels'][index]).strip() for index in rec['answer_ids']]+list(rec.get('answers_text',[]))))
        assert row['present']==bool(rec['answer_ids']) and row['gold']==np.flatnonzero(rec['gold_mask']).tolist()
        for method in methods:
            result=read(root/'cwq_answers'/f'{key}_{method}.json')
            assert result['qid']==key and result['method']==method
            text=result['answer'].strip();braces=re.findall(r'\{(.*?)\}',text)
            valid=bool(text and (not braces or braces[-1].strip()))
            answer_hit=hit(text,gold) if valid else 0.0
            answer_f1=f1(text,gold) if valid else 0.0
            recall=len(set(row['selected'][method])&set(row['gold']))/len(row['gold']) if row['gold'] else ''
            rows.append(dict(qid=key,method=method,path=bool(row['gold']),present=row['present'],recall=recall,hit=answer_hit,f1=answer_f1,empty=not valid,tokens=result['tokens']))
    for group in ('all','path','present','absent'):
        selected=[row for row in rows if group=='all' or (not row['present'] if group=='absent' else row[group])]
        groups={method:[row for row in selected if row['method']==method] for method in methods}
        for method,part in groups.items():
            assert [row['qid'] for row in part]==[row['qid'] for row in groups['lhd']]
            item=dict(group=group,method=method,n=len(part),empty=sum(row['empty'] for row in part),recall=np.mean([row['recall'] for row in part]) if group=='path' else '')
            for metric in ('hit','f1','tokens'):
                item[metric]=np.mean([row[metric] for row in part])
                if metric!='tokens' and method!='lhd':
                    paired.append(dict(group=group,baseline=method,metric=metric,**compare([row[metric] for row in groups['lhd']],[row[metric] for row in part])))
            print(item);summary.append(item)
    store('cwq_metrics.csv',summary);store('cwq_per_query.csv',rows);store('cwq_pairs.csv',paired)

if __name__=='__main__':
    {'cwq':cwq,'scale':scale}[sys.argv[1]]()

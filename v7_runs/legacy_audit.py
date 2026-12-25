from pathlib import Path
import json,pickle,sys,os
import numpy as np
from report import store,read,compare,root
sys.path.insert(0,str(Path.home()/'scsa'))
from std_metrics import hit,f1,ID_SUFFIX

work=Path(os.environ.get('SCSA_LOCAL',r'D:\scsa_work'))
runs=work/'runs'
def load(path):
    with path.open('rb') as stream:return pickle.load(stream)

coverage=[]
for label,suffix in [('GTSQA',''),('CWQ','cwq_'),('WebQSP','webqsp_')]:
    if label=='CWQ':
        values=[row['covered']/len(row['gold']) for row in read(root/'cwq_selection.json') if row['gold']]
    else:
        feats=load(runs/'lhd'/f'featsU_{suffix}test_s42.pkl')
        values=[len(set(row['gold'])&{edge for hyp in row['hyps'] for edge in hyp['tids']})/len(row['gold']) for row in feats.values() if row['gold']]
    coverage.append(dict(dataset=label,n=len(values),mean=np.mean(values),complete=np.mean(np.array(values)==1)))
print(coverage);store('coverage.csv',coverage)
web=load(work/'data/proc/webqsp_test.pkl')
summary=[]
for method in ('topk','star','lhdL'):
    answers=read(runs/f'reader_webqsp_{method}_50_all.json')
    scores=[]
    for rec in web:
        gold=list(dict.fromkeys([ID_SUFFIX.sub('',rec['ent_labels'][index]).strip() for index in rec['answer_ids']]+list(rec.get('answers_text',[]))))
        text=answers.get(str(rec['id']),{}).get('answer','').strip()
        scores.append([float(bool(rec['answer_ids'])),hit(text,gold) if text else 0.,f1(text,gold) if text else 0.,int(not text)])
    matrix=np.asarray(scores)
    summary.append(dict(method=method,n=len(web),missing=int(matrix[:,3].sum()),hit=matrix[:,1].mean(),f1=matrix[:,2].mean(),present=matrix[matrix[:,0]==1,1].mean(),absent=matrix[matrix[:,0]==0,1].mean()))
print(summary);store('webqsp.csv',summary)
gts=[]
for prefix,suffix in [('D','_r1'),('Q','')]:
    for method in ('topk','star','lhdL'):
        for budget in (25,50,100):
            end='_s42' if prefix=='D' and method=='lhdL' else suffix
            path=runs/f'reader{prefix}_{method}_{budget}{end}.json'
            if not path.exists():continue
            data=read(path)
            gts.append(dict(reader=prefix,method=method,budget=budget,n=len(data),empty=sum(not row.get('answer','').strip() for row in data.values()),sah=np.mean([str(row['em'])=='True' for row in data.values()])))
store('gtsqa.csv',gts)

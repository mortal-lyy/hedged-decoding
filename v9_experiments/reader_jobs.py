import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from fixed import load, root, work, save

source = Path(os.getenv('SCSA_CODE', str(root.parent/'scsa')))/'reader.py'
parts = {node.targets[0].id:ast.literal_eval(node.value) for node in ast.parse(source.read_text(encoding='utf8')).body if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('SYSTEM','FEW')}
suffix = re.compile(r'\s*\((?:Q|P)\d+\)\s*$')
folder = root/'02_fixed'


def clean(label):
    return suffix.sub('',label).strip()


def messages(record, selected):
    lines = [', '.join([clean(record['ent_labels'][record['h'][edge]]),clean(record['rel_labels'][record['r'][edge]]),clean(record['ent_labels'][record['t'][edge]])]) for edge in selected]
    prompt = 'Question: '+record['question']+'\n Knowledge Triplets: '+'\n'.join(lines)
    return [dict(role='user',content=parts['SYSTEM'])]+parts['FEW']+[dict(role='user',content=prompt)]


def prepare(dataset):
    records = {record['id']:record for record in load(work/'data/proc'/('test.pkl' if dataset=='gtsqa' else 'webqsp_test.pkl'))}
    selections = [json.loads(line) for line in (folder/f'{dataset}_selections.jsonl').read_text(encoding='utf8').splitlines()]
    assert set(records)=={row['qid'] for row in selections} and len(records)==len(selections)
    inventory = []
    answers = []
    limits = (25,50,100) if dataset=='gtsqa' else (50,)
    for row in selections:
        key = row['qid']
        record = records[key]
        assert row['edges']==len(record['h'])
        labels = [clean(record['ent_labels'][index]) for index in record['answer_ids']]+list(record.get('answers_text',[]))
        answers.append(dict(qid=key,answers=list(dict.fromkeys(value for value in labels if value.strip())),present=bool(record['answer_ids'])))
        for budget in limits:
            for method in ('topk','fixed','learned'):
                selected = row['selections'][str(budget)][method]
                assert len(set(selected))==len(selected)==min(budget,len(record['h']))
                prompt = messages(record,selected)
                digest = hashlib.sha256(json.dumps(prompt,ensure_ascii=False).encode()).hexdigest()
                inventory.append(dict(qid=key,method=method,budget=budget,count=len(selected),sha256=digest))
    save(folder/f'{dataset}_reader_manifest.json',inventory)
    save(folder/f'{dataset}_reader_labels.json',answers)
    print(dataset,'prompts',len(inventory),'unique',len({row['sha256'] for row in inventory}),'questions',len(answers),'no gold answer',sum(not row['answers'] for row in answers),flush=True)


if __name__=='__main__':
    for dataset in ('gtsqa','webqsp'):
        prepare(dataset)

import ast,hashlib,json,os,pickle,re,sys,time
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM

root=Path(__file__).resolve().parent
folder=root/'Qwen2.5-7B-Instruct'
torch.manual_seed(42)
torch.set_num_threads(1)
assert not json.loads((root/'cwq_differences.json').read_text())
source=Path(os.environ['SCSA_CODE'])/'reader.py'
constants={item.targets[0].id:ast.literal_eval(item.value) for item in ast.parse(source.read_text()).body if isinstance(item,ast.Assign) and isinstance(item.targets[0],ast.Name) and item.targets[0].id in ('SYSTEM','FEW')}
with (Path(os.environ['P'])/'cwq_test.pkl').open('rb') as stream:
    records={rec['id']:rec for rec in pickle.load(stream)}
selection=json.loads((root/'cwq_selection.json').read_text())
assert len(records)==len(selection)==3531
tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True,padding_side='left')
model=AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa',use_safetensors=True).to('cuda').eval()
model.generation_config.do_sample=False
model.generation_config.top_p=None
model.generation_config.top_k=None
model.generation_config.temperature=None
model.generation_config.repetition_penalty=1.0
suffix=re.compile(r'\s*\((?:Q|P)\d+\)\s*$')

def clean(label):
    return suffix.sub('',label).strip()

def prompt(rec,selected):
    lines=[', '.join([clean(rec['ent_labels'][rec['h'][edge]]),clean(rec['rel_labels'][rec['r'][edge]]),clean(rec['ent_labels'][rec['t'][edge]])]) for edge in selected]
    text='Question: '+rec['question']+'\n Knowledge Triplets: '+'\n'.join(lines)
    messages=[dict(role='user',content=constants['SYSTEM'])]+constants['FEW']+[dict(role='user',content=text)]
    return tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)

answers=root/'cwq_answers'
answers.mkdir(exist_ok=True)
pending={}
for row in selection:
    key=row['qid']
    for method,selected in row['selected'].items():
        text=prompt(records[key],selected)
        digest=hashlib.sha256(text.encode()).hexdigest()
        path=answers/f'{key}_{method}.json'
        if path.exists():
            assert json.loads(path.read_text())['sha256']==digest
            continue
        if digest not in pending:
            pending[digest]=(text,[])
        pending[digest][1].append((path,key,method))
del records
jobs=[]
items=list(pending.items())
for start in range(0,len(items),256):
    block=items[start:start+256]
    encoded=tokenizer([values[0] for digest,values in block],add_special_tokens=False)['input_ids']
    jobs.extend((tokens,digest,targets) for tokens,(digest,(text,targets)) in zip(encoded,block))
del items,pending
jobs.sort(key=lambda job:len(job[0]))
print('unique',len(jobs),'remaining',sum(len(job[2]) for job in jobs),'lengths',len(jobs[0][0]) if jobs else 0,len(jobs[-1][0]) if jobs else 0,flush=True)
start=time.monotonic()
finished=0
with torch.inference_mode():
    while finished<len(jobs):
        size=min(64,len(jobs)-finished)
        while size>1 and len(jobs[finished+size-1][0])*size>58000:
            size-=1
        batch=jobs[finished:finished+size]
        inputs=tokenizer.pad([dict(input_ids=job[0]) for job in batch],return_tensors='pt',padding=True).to('cuda')
        width=inputs.input_ids.shape[1]
        outputs=model.generate(**inputs,max_new_tokens=300,do_sample=False,pad_token_id=tokenizer.pad_token_id,use_cache=True)
        texts=tokenizer.batch_decode(outputs[:,width:],skip_special_tokens=True)
        for (tokens,digest,targets),answer in zip(batch,texts):
            for path,key,method in targets:
                row=dict(qid=key,method=method,sha256=digest,answer=answer,tokens=len(tokens))
                temp=path.with_suffix('.part');temp.write_text(json.dumps(row));temp.replace(path)
        finished+=size
        print(finished,len(jobs),width,outputs.shape[1]-width,round(time.monotonic()-start,1),round(torch.cuda.max_memory_allocated()/2**30,1),flush=True)
assert len(list(answers.glob('*.json')))==10593
print('DONE')

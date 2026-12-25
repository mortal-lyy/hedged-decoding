import hashlib
import json
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from reader_jobs import folder, messages, root, load, work
from fixed import read

weights = work/'v7_1218/Qwen2.5-7B-Instruct'
torch.manual_seed(42)
torch.set_num_threads(1)
tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True, padding_side='left')
model = AutoModelForCausalLM.from_pretrained(weights, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='sdpa', use_safetensors=True).to('cuda').eval()
model.generation_config.do_sample = False
model.generation_config.top_p = model.generation_config.top_k = model.generation_config.temperature = None
model.generation_config.repetition_penalty = 1.0


@torch.inference_mode()
def run(dataset, budget):
    start = time.monotonic()
    output = root/'answers'/f'{dataset}_{budget}'
    output.mkdir(parents=True, exist_ok=True)
    records = {rec['id']:rec for rec in load(work/'data/proc'/('test.pkl' if dataset=='gtsqa' else 'webqsp_test.pkl'))}
    selections = {row['qid']:row['selections'][str(budget)] for row in map(json.loads,(folder/f'{dataset}_selections.jsonl').read_text().splitlines())}
    manifest = [row for row in read(folder/f'{dataset}_reader_manifest.json') if row['budget']==budget]
    assert len(manifest)==3*len(records) and set(records)==set(selections)
    assert len({(row['qid'],row['method']) for row in manifest})==len(manifest)
    pending = {}
    for row in manifest:
        key, method = row['qid'], row['method']
        prompt = messages(records[key], selections[key][method])
        digest = hashlib.sha256(json.dumps(prompt,ensure_ascii=False).encode()).hexdigest()
        assert digest==row['sha256'], (key,method,digest)
        path = output/f'{key}_{method}.json'
        if path.exists():
            previous = read(path)
            assert all(previous[name]==value for name,value in row.items()) and isinstance(previous['answer'],str)
            continue
        if digest not in pending:
            text = tokenizer.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True)
            pending[digest] = (text,[])
        pending[digest][1].append((path,row))
    del records, selections
    jobs = []
    items = list(pending.values())
    for start_index in range(0,len(items),256):
        block = items[start_index:start_index+256]
        tokens = tokenizer([item[0] for item in block],add_special_tokens=False)['input_ids']
        jobs.extend((ids,targets) for ids,(_,targets) in zip(tokens,block))
    jobs.sort(key=lambda job:len(job[0]))
    print('VERIFIED',dataset,budget,len(manifest),'pending unique',len(jobs),flush=True)
    done = 0
    while done<len(jobs):
        size = min(64,len(jobs)-done)
        while size>1 and len(jobs[done+size-1][0])*size>58000:
            size -= 1
        batch = jobs[done:done+size]
        inputs = tokenizer.pad([dict(input_ids=job[0]) for job in batch],return_tensors='pt',padding=True).to('cuda')
        width = inputs.input_ids.shape[1]
        assert width+300<=model.config.max_position_embeddings
        generated = model.generate(**inputs,max_new_tokens=300,do_sample=False,pad_token_id=tokenizer.pad_token_id,use_cache=True)
        answers = tokenizer.batch_decode(generated[:,width:],skip_special_tokens=True)
        for (tokens,targets),answer in zip(batch,answers):
            for path,row in targets:
                temp = path.with_suffix('.part')
                temp.write_text(json.dumps(dict(row,answer=answer,tokens=len(tokens))))
                temp.replace(path)
        done += size
        print(dataset,budget,done,len(jobs),'seconds',round(time.monotonic()-start,1),'peakGiB',round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
    assert len(list(output.glob('*.json')))==len(manifest)
    print('DONE',dataset,budget,len(manifest),flush=True)


for dataset,budget in [('gtsqa',50),('webqsp',50),('gtsqa',25),('gtsqa',100)]:
    run(dataset,budget)

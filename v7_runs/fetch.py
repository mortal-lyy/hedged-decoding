import hashlib, json, subprocess, concurrent.futures
from pathlib import Path

root=Path(__file__).resolve().parent
folder=root/'Qwen2.5-7B-Instruct'
folder.mkdir(exist_ok=True)
name='Qwen/Qwen2.5-7B-Instruct'
host='https://www.modelscope.cn'
cmd=['curl','-fsSL','--retry','4','--connect-timeout','20','--speed-limit','8192','--speed-time','45']
files=json.loads(subprocess.check_output(cmd+[f'{host}/api/v1/models/{name}/repo/files?Revision=master&Recursive=true']))['Data']['Files']
manifest={file['Path']:file['Sha256'] for file in files if file['Path'] in {'LICENSE','tokenizer.json','config.json','generation_config.json','merges.txt','tokenizer_config.json','vocab.json','model.safetensors.index.json'} or file['Path'] in {f'model-{part:05}-of-00004.safetensors' for part in range(1,5)}}
assert len(manifest)==12
(root/'model_manifest.json').write_text(json.dumps(manifest,indent=2))

def fetch(filename):
    final=folder/filename
    temp=final.with_suffix(final.suffix+'.part')
    if not final.exists():
        subprocess.run(cmd+['-C','-','-o',str(temp),f'{host}/models/{name}/resolve/master/{filename}'],check=True)
    with (final if final.exists() else temp).open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==manifest[filename], filename
    if not final.exists():
        temp.replace(final)
    print('verified',filename,flush=True)

with concurrent.futures.ThreadPoolExecutor(4) as pool:
    list(pool.map(fetch,manifest))
print('DONE')

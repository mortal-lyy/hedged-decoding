import concurrent.futures,hashlib,json,os,random,subprocess,time
from pathlib import Path

root=Path(__file__).resolve().parent
folder=root/'Qwen2.5-7B-Instruct'
manifest=json.loads((root/'model_manifest.json').read_text())
host='https://www.modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct/resolve/master/'
sizes=[3945441440,3864726352,3864726424,3556377672]
block=24*1024**2
tasks=[]
for name in manifest:
    final=folder/name
    if final.exists():
        continue
    temp=folder/(name+'.part')
    size=sizes[int(name[6:11])-1] if name.endswith('.safetensors') else 0
    if size:
        temp.touch(exist_ok=True)
        with temp.open('rb') as source:
            position=0
            while position<size:
                try:
                    start=os.lseek(source.fileno(),position,os.SEEK_HOLE)
                except OSError:
                    start=position
                if start>=size:break
                try:
                    stop=os.lseek(source.fileno(),start,os.SEEK_DATA)
                except OSError:
                    stop=size
                start=max(0,start-8192)
                position=stop
                stop=min(stop+8192,size)
                tasks.extend((name,offset,min(stop,offset+block)) for offset in range(start,stop,block))
    else:
        tasks.append((name,0,0))

def fetch(task):
    name,start,end=task
    temp=folder/(name+'.part')
    command=['curl','-fsSL','--connect-timeout','25','--speed-limit','16384','--speed-time','60','--max-time','900']
    if end:
        command+=['--range',f'{start}-{end-1}']
    for retry in range(5):
        response=subprocess.run(command+[host+name],stdout=subprocess.PIPE)
        if response.returncode==0 and (not end or len(response.stdout)==end-start):
            with temp.open('r+b' if temp.exists() else 'wb') as stream:
                stream.seek(start);stream.write(response.stdout)
            return
        time.sleep(2+retry*4)
    raise RuntimeError(task)

random.Random(42).shuffle(tasks)
print('segments',len(tasks))
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    jobs=[pool.submit(fetch,task) for task in tasks]
    for index,job in enumerate(concurrent.futures.as_completed(jobs),1):
        job.result()
        if index%5==0:print(index,'of',len(jobs),flush=True)
for name,checksum in manifest.items():
    final=folder/name
    temp=folder/(name+'.part')
    with (final if final.exists() else temp).open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==checksum,name
    if not final.exists(): temp.replace(final)
    print('verified',name)
print('DONE')

import gc
import json
import os
import resource
import threading
from http.server import HTTPServer
import numpy as np
import torch
from replay import caps,methods,plan,submit,root,read,save,work
from online_smoke import Engine,Handler


def summarize(cap,rows):
    results = {}
    for method in methods:
        part = [row for row in rows if row['method']==method and row['phase']>0]
        assert len(part)==600 and len({row['key'] for row in part})==200
        sizes = [row['edges'] for row in part]
        latency = [row['client_ms'] for row in part]
        varied = 0
        for key in {row['key'] for row in part}:
            repeated = [row for row in part if row['key']==key]
            assert sorted(row['phase'] for row in repeated)==[1,2,3]
            varied += int(len({tuple(map(tuple,row['triples'])) for row in repeated})>1)
        results[method] = dict(n=len(part),mean_edges=float(np.mean(sizes)),min_edges=min(sizes),at_cap=sum(size==cap for size in sizes),recall=float(np.mean([row['recall'] for row in part])),p50_ms=float(np.median(latency)),p95_ms=float(np.percentile(latency,95)),mean_ms=float(np.mean(latency)),changed_lists=varied)
    return results


def run(cap,schedule,groups,server):
    folder = root/'06_online_results'
    path = folder/f'formal_{cap}.jsonl'
    output = folder/f'summary_{cap}.json'
    records = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    assert len(schedule)==1860 and len(records)<=1800
    digests = {}
    for row in records:
        assert row['success'] and row['formal'] and row['decoder_version']==4 and row['indexed']
        assert row['digest']==digests.setdefault(row['key'],row['digest'])
    expected = [(size,phase,key,method) for size,phase,key,method in schedule if phase]
    assert [(row['cap'],row['phase'],row['key'],row['method']) for row in records]==expected[:len(records)]
    if len(records)<1800:
        torch.cuda.reset_peak_memory_stats()
        warm = folder/f'warm_{cap}_{len(records)}_{os.getpid()}.jsonl'
        pending = schedule[:60]+expected[len(records):]
        with path.open('a') as stream,warm.open('x') as warmup:
            for size,phase,key,method in pending:
                public,gold = groups[int(phase>0)][key]
                try:
                    answer,elapsed = submit(server.server_address,public,method,size)
                    assert answer['edges']>0 and len(answer['triples'])==min(answer['edges'],50)
                    assert answer['digest']==digests.setdefault(key if phase else ('warm',key),answer['digest'])
                    hits = len(gold.intersection(map(tuple,answer['triples'])))
                    row = dict(answer,success=True,cap=size,phase=phase,key=key,formal=phase>0,client_ms=elapsed,gold=len(gold),hits=hits,recall=hits/len(gold),decoder_version=4,indexed=True,peak_mib=torch.cuda.max_memory_allocated()/2**20,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                except Exception as error:
                    with (folder/'failures.jsonl').open('a') as failure:
                        failure.write(json.dumps(dict(cap=cap,phase=phase,key=key,method=method,error=repr(error)))+'\n')
                    raise
                target = stream if phase else warmup
                target.write(json.dumps(row,allow_nan=False)+'\n')
                target.flush()
                if phase:
                    records.append(row)
                    if len(records)%60==0:
                        print('progress',cap,len(records),flush=True)
    results = summarize(cap,records)
    save(output,results)
    print('TIER DONE',cap,results,flush=True)


def main():
    validation,test,schedule = plan()
    assert [list(item) for item in schedule]==read(root/'05_online_service/schedule.json')
    engine = Engine(work/'data/ogbl_wikikg2')
    assert engine.indexed and engine.version==4 and len(engine.graph.src)==15235288
    gc.collect()
    gc.freeze()
    with HTTPServer(('127.0.0.1',0),Handler) as server:
        server.engine = engine
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            checks = []
            for old in read(root/'05_online_service/pilot.json'):
                answer,latency = submit(server.server_address,validation[old['key']][0],old['method'],old['cap'])
                assert all(answer[field]==old[field] for field in ('edges','triples','digest'))
                checks.append(dict(answer,client_ms=latency,cap=old['cap'],key=old['key'],formal=False))
                print('indexed pilot',old['cap'],old['method'],round(latency,1),flush=True)
            assert len(checks)==9
            save(root/'05_online_service/indexed_pilot.json',checks)
            if os.getenv('PILOT_ONLY')=='1':
                return
            for cap in caps:
                run(cap,[item for item in schedule if item[0]==cap],(validation,test),server)
        finally:
            server.shutdown()
            thread.join()


if __name__=='__main__':
    main()

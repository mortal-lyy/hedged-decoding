import argparse
import http.client
import json
import random
import re
import threading
import time
from http.server import HTTPServer
from pathlib import Path

from fixed import load, read, root, save, work

methods = ('topk','fixed','learned')
caps = (15000,100000,1000000)
output = root/'05_online_service'


def identifier(label, prefix):
    match = re.search(r'\(('+prefix+r'\d+)\)\s*$',label)
    if not match:
        raise ValueError('Missing Wikidata identifier: '+label[:120])
    return match.group(1)


def problem(record):
    nodes = record['ent_labels']
    seeds = [identifier(nodes[index],'Q') for index in record['seed_ids']]
    gold = []
    for index in record['gold_mask'].nonzero()[0]:
        gold.append((identifier(nodes[record['h'][index]],'Q'),identifier(record['rel_labels'][record['r'][index]],'P'),identifier(nodes[record['t'][index]],'Q')))
    assert seeds and gold and len(gold)==len(set(gold))
    return dict(question=record['question'],seeds=seeds),set(gold)


def plan():
    ids = read(root/'01_reproduction/ids.json')
    assert len(ids)==len(set(ids))==200
    test = {record['id']:problem(record) for record in load(work/'data/proc/test_sub400.pkl') if record['id'] in ids}
    validation = {record['id']:problem(record) for record in load(work/'data/proc/hardval.pkl')[:20]}
    assert len(test)==200 and len(validation)==20
    assert not {record[0]['question'] for record in test.values()}.intersection(record[0]['question'] for record in validation.values())
    schedule = []
    rng = random.Random(42)
    for cap in caps:
        for phase, group in enumerate((validation,test,test,test)):
            keys = list(group)
            rng.shuffle(keys)
            for key in keys:
                offset=(list(group).index(key)+phase)%3
                for method in methods[offset:]+methods[:offset]:
                    schedule.append((cap,phase,key,method))
    assert len(schedule)==5580 and sum(phase>0 for cap,phase,key,method in schedule)==5400
    return validation,test,schedule


def submit(address, public, method, cap):
    payload = dict(public,method=method,cap=cap)
    assert set(payload)=={'question','seeds','method','cap'}
    connection = http.client.HTTPConnection(*address,timeout=300)
    begin = time.perf_counter()
    try:
        connection.request('POST','/retrieve',body=json.dumps(payload))
        response = connection.getresponse()
        raw = response.read()
        latency = (time.perf_counter()-begin)*1000
        if response.status!=200:
            raise RuntimeError('HTTP '+str(response.status))
        answer = json.loads(raw)
        assert answer['method']==method and 0<=answer['edges']<=cap
        assert len(set(map(tuple,answer['triples'])))==len(answer['triples'])==min(50,answer['edges'])
        return answer,latency
    finally:
        connection.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('plan','demo','formal'))
    parser.add_argument('--graph',type=Path)
    args=parser.parse_args()
    validation,test,schedule=plan()
    if args.mode=='plan':
        save(output/'schedule.json',schedule)
        print('test',len(test),'warmup',len(validation),'schedule',len(schedule),'gold edges',sum(len(item[1]) for item in test.values()))
        return
    from online_smoke import Engine, Handler
    demo=args.mode=='demo'
    if demo:
        graph=work/'server_transfer/_smoke/mock_kg'
    else:
        if not args.graph or args.graph.resolve()!=(work/'data/ogbl_wikikg2').resolve():
            raise ValueError('Specify complete processed WikiKG2 graph')
        graph=args.graph
    engine=Engine(graph)
    if demo:
        possible=[key for key,(public,gold) in validation.items() if all(node in engine.graph.qid2node for node in public['seeds'])]
        if not possible:
            raise RuntimeError('No mapped validation question')
        schedule=[(15000,0,possible[0],method) for method in methods]
    else:
        assert len(engine.graph.src)>10000000
    destination=output/'demo_replay.jsonl' if demo else root/'06_online_results/formal.jsonl'
    destination.parent.mkdir(exist_ok=True)
    checked={}
    failures=0
    with destination.open('x',encoding='utf8') as stream, HTTPServer(('127.0.0.1',0),Handler) as server:
        server.engine=engine
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            for index,(cap,phase,key,method) in enumerate(schedule):
                public,gold=(test if phase else validation)[key]
                row=dict(cap=cap,phase=phase,key=key,method=method,formal=not demo and phase>0,gold=len(gold),decoder_version=engine.version)
                try:
                    answer,latency=submit(server.server_address,public,method,cap)
                    group=(cap,bool(phase),key)
                    if answer['digest']!=checked.setdefault(group,answer['digest']):
                        raise RuntimeError('Graph input changed across requests')
                    hits=len(gold.intersection(map(tuple,answer['triples'])))
                    row.update(answer,client_ms=latency,hits=hits,recall=hits/len(gold),success=True)
                except Exception as exc:
                    failures+=1
                    row.update(success=False,error=str(exc),recall=0.0)
                stream.write(json.dumps(row,allow_nan=False)+'\n')
                stream.flush()
                if (index+1)%50==0:
                    print(index+1,'failures',failures,flush=True)
        finally:
            server.shutdown()
            thread.join()
    print('completed',len(schedule),'failures',failures)
    if failures:
        raise RuntimeError('Review failed requests before reporting')


if __name__=='__main__':
    main()

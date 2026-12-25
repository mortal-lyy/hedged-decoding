import gc
import sys
from replay import plan, methods, caps
from budget_engine import Engine, Handler, HTTPServer, threading, http, json, work, root

worker, workers = map(int, sys.argv[1:])
folder = root/'09_budget_v9'
_, test, schedule = plan()
engine = Engine(work/'data/ogbl_wikikg2')
assert engine.indexed and engine.version==4 and len(engine.graph.src)==15235288
gc.collect()
gc.freeze()
with HTTPServer(('127.0.0.1',0),Handler) as server:
    server.engine = engine
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for cap in caps:
        previous = {}
        for line in (root/f'06_online_results/formal_{cap}.jsonl').open():
            row = json.loads(line)
            if row['phase']==1:
                previous[row['key'],row['method']]=row
        assert len(previous)==600
        path=folder/f'budget_{cap}_{worker}.jsonl'
        done={json.loads(line)['key'] for line in path.open()} if path.exists() else set()
        keys=[key for size,phase,key,method in schedule if size==cap and phase==1 and method=='learned'][worker::workers]
        with path.open('a') as stream:
            for key in keys:
                if key in done: continue
                public,gold=test[key]
                client=http.client.HTTPConnection(*server.server_address,timeout=600)
                client.request('POST','/retrieve',body=json.dumps(dict(public,method='learned',cap=cap)))
                response=client.getresponse()
                assert response.status==200
                result=json.loads(response.read())
                client.close()
                result.update(key=key,gold=sorted(gold),hits={})
                for method in methods:
                    old=previous[key,method]
                    assert result['edges']==cap and result['digest']==old['digest']
                    result['hits'][method]={}
                    for budget,triples in result['outputs'][method].items():
                        selected=set(map(tuple,triples))
                        assert len(selected)==len(triples)==int(budget)
                        result['hits'][method][budget]=len(selected & gold)
                        if budget=='50':
                            assert len(selected & gold)==old['hits'], (key,method,'hits')
                            if selected!=set(map(tuple,old['triples'])): print('SET_CHANGE',key,method)
                stream.write(json.dumps(result)+'\n')
                stream.flush()
                print('DONE',cap,key)
    server.shutdown()
print('COMPLETE',worker)

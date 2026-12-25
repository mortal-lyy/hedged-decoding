import hashlib
import http.client
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import torch
from fixed import root, runs, work, save, fill
from embed_cache import HFEncoder, encode, clean
from fast_decode import fixed, learned_features
from scoring import scorer, score_chunks
from server.s1.s1_expand import KG
from verify import config, order


class Engine:
    def __init__(self, graph):
        self.version = int(os.environ.get('DECODE_VERSION','3'))
        if self.version not in (3,4):
            raise ValueError('DECODE_VERSION must be 3 or 4')
        if self.version == 4:
            import csr_search
        self.graph = KG(graph)
        self.encoder = HFEncoder(str(work/'models/gte-large-en-v1.5'),'cuda')
        self.models = [scorer(runs/name,'cuda') for name in ('ret_full_gte_s42.pt','ret_chain_s42.pt')]
        location = work/'data/emb_gte'
        self.lookup = {label:index for index,label in enumerate(json.loads((location/'labels.json').read_text(encoding='utf8')))}
        self.vectors = np.load(location/'emb.npy', mmap_mode='r')
        self.indexed = os.getenv('STATIC_INDEX')=='1'
        if self.indexed:
            self.node_table = self.table(self.graph.node_labels,self.graph.node_ids)
            self.rel_table = self.table(self.graph.rel_labels,self.graph.rel_ids)
            del self.lookup,self.vectors

    def table(self, names, identifiers):
        table = torch.empty((len(names),self.vectors.shape[1]),device='cuda',dtype=torch.float16)
        missing = 0
        for start in range(0,len(names),8192):
            labels = [f'{name} ({key})' for name,key in zip(names[start:start+8192],identifiers[start:start+8192])]
            values,count = self.embeddings(labels)
            table[start:start+len(labels)] = values.half()
            missing += count
        print('static index',len(names),'computed',missing,flush=True)
        return table

    def embeddings(self, labels):
        indices = np.asarray([self.lookup.get(label,-1) for label in labels])
        missing = indices < 0
        values = self.vectors[indices].astype(np.float32)
        if missing.any():
            values[missing] = encode(self.encoder,[clean(labels[index]) for index in np.flatnonzero(missing)],64)
        return torch.from_numpy(values).to('cuda'), int(missing.sum())

    @torch.inference_mode()
    def answer(self, question, seeds, method, cap):
        assert method in ('topk','fixed','learned') and 0 < cap <= 1000000
        graph = self.graph
        linked = [graph.qid2node[item] for item in seeds]
        start = time.perf_counter()
        query = torch.from_numpy(encode(self.encoder,[question],1).astype(np.float32)).to('cuda')
        torch.cuda.synchronize()
        encoded = time.perf_counter()
        edge_ids = graph.expand(linked,cap,np.random.default_rng(42))
        if not len(edge_ids):
            return dict(edges=0,triples=[],digest='empty',method=method)
        source = graph.src[edge_ids]
        target = graph.dst[edge_ids]
        nodes, inverse = np.unique(np.concatenate([source,target,linked]),return_inverse=True)
        relations, rel_ids = np.unique(graph.rel[edge_ids],return_inverse=True)
        heads, tails, seed_ids = np.split(inverse,[len(source),2*len(source)])
        if self.indexed:
            entity_labels = nodes
        else:
            entity_labels = [f'{graph.node_labels[index]} ({graph.node_ids[index]})' for index in nodes]
            relation_labels = [f'{graph.rel_labels[index]} ({graph.rel_ids[index]})' for index in relations]
        record = dict(h=heads,t=tails,r=rel_ids,seed_ids=seed_ids.tolist(),ent_labels=entity_labels)
        extracted = time.perf_counter()
        if self.indexed:
            entities = self.node_table[torch.as_tensor(nodes,device='cuda',dtype=torch.long)].float()
            labels = self.rel_table[torch.as_tensor(relations,device='cuda',dtype=torch.long)].float()
            miss_ent = miss_rel = 0
        else:
            entities,miss_ent = self.embeddings(entity_labels)
            labels,miss_rel = self.embeddings(relation_labels)
        topic = torch.zeros(len(nodes),device='cuda',dtype=torch.long)
        topic[seed_ids.tolist()] = 1
        inputs = tuple(torch.as_tensor(array,dtype=torch.long,device='cuda') for array in (heads,rel_ids,tails)) + (query,entities,labels,torch.nn.functional.one_hot(topic,2).float())
        features = self.models[0].node_feats(entities,inputs[-1],torch.stack(inputs[0:3:2],0))
        scores = score_chunks(self.models[0],inputs,16384,features)
        ranks = score_chunks(self.models[1],inputs,16384,features) if method=='learned' else None
        scored = time.perf_counter()
        if method=='learned':
            selection = fill(order(learned_features(record,scores,ranks,self.version)),scores,50)
        elif method=='fixed':
            selection = fixed(record,scores,config['50'],50,self.version)
        else:
            selection = fill([],scores,50)
        triples = [(str(graph.node_ids[source[index]]),str(graph.rel_ids[graph.rel[edge_ids[index]]]),str(graph.node_ids[target[index]])) for index in selection]
        assert len(set(triples))==len(triples)==min(50,len(edge_ids))
        finished = time.perf_counter()
        return dict(method=method,edges=len(edge_ids),digest=hashlib.sha256(edge_ids.tobytes()).hexdigest(),triples=triples,missing_vectors=miss_ent+miss_rel,ms=dict(encoding=1000*(encoded-start),graph=1000*(extracted-encoded),scoring=1000*(scored-extracted),selection=1000*(finished-scored)))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_POST(self):
        length = int(self.headers['Content-Length'])
        if self.path!='/retrieve' or not 0<length<=16384:
            self.send_error(400)
            return
        request = json.loads(self.rfile.read(length))
        if not isinstance(request,dict) or set(request) != {'question','seeds','method','cap'}:
            self.send_error(400)
            return
        response = json.dumps(self.server.engine.answer(**request)).encode()
        self.send_response(200)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(response)))
        self.end_headers()
        self.wfile.write(response)


def smoke():
    engine = Engine(work/'server_transfer/_smoke/mock_kg')
    results = []
    with HTTPServer(('127.0.0.1',0),Handler) as server:
        server.engine = engine
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            for method in ('topk','fixed','learned'):
                connection = http.client.HTTPConnection(*server.server_address,timeout=180)
                request = dict(question='Which organizations is Egypt a member of?',seeds=['Q79'],method=method,cap=15000)
                started = time.perf_counter()
                connection.request('POST','/retrieve',body=json.dumps(request))
                response=connection.getresponse()
                assert response.status==200
                row=json.loads(response.read())
                row['client_ms']=1000*(time.perf_counter()-started)
                connection.close()
                assert row['edges']>=50 and len(row['triples'])==50
                results.append(row)
                print(method,row['edges'],len(row['triples']),row['missing_vectors'],flush=True)
        finally:
            server.shutdown()
            thread.join()
    assert len({row['digest'] for row in results})==1
    save(root/'05_online_service/smoke.json',dict(source='mock_kg',formal=False,requests=results))


if __name__=='__main__':
    smoke()

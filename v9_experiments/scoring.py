import time
import numpy as np
import torch
from fixed import root, runs, work, load, save
from retriever import Retriever, EmbCache, to_tensors


def scorer(path, device):
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert state.get('arch') != 'official'
    model = Retriever(state['dim'])
    model.load_state_dict(state['state'])
    return model.to(device).eval()


@torch.inference_mode()
def score_chunks(model, tensors, size, nodes=None):
    heads, relations, tails, query, entities, labels, seeds = tensors
    if nodes is None:
        nodes = model.node_feats(entities, seeds, torch.stack([heads,tails],0))
    output = torch.empty(len(heads), dtype=nodes.dtype, device=nodes.device)
    for start in range(0,len(heads),size):
        block = slice(start,start+size)
        features = torch.cat([query.expand(len(heads[block]),-1), nodes[heads[block]], labels[relations[block]], nodes[tails[block]]],1)
        output[block] = model.pred(features).squeeze(-1).sigmoid()
        del features
    return output.cpu().numpy()


@torch.inference_mode()
def check():
    device = 'cuda'
    torch.set_num_threads(1)
    cache = EmbCache(work/'data/emb_gte')
    records = load(work/'data/proc/hardval.pkl')
    candidates = [item for item in records if 16500 <= len(item['h']) <= 36000]
    chosen = sorted(candidates,key=lambda item:len(item['h']))[-3:]
    assert len(chosen)==3
    models = [scorer(runs/name,device) for name in ('ret_full_gte_s42.pt','ret_chain_s42.pt')]
    results=[]
    for record in chosen:
        inputs = to_tensors(record,cache,device)
        nodes = models[0].node_feats(inputs[4], inputs[-1],torch.stack([inputs[0],inputs[2]],0))
        for index, model in enumerate(models):
            reference = model(*inputs).sigmoid().cpu().numpy()
            assert np.isfinite(reference).all()
            for size in (4096,16384,32768,65536,131072):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
                output = score_chunks(model,inputs,size,nodes)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter()-start)*1000
                diff = float(np.max(np.abs(reference-output)))
                equal = np.array_equal(np.argsort(-reference)[:50],np.argsort(-output)[:50])
                assert np.isfinite(output).all()
                results.append(dict(qid=record['id'],edges=len(output),model=index,chunk=size,ms=elapsed,max_abs=diff,same_top50=equal,peak_mib=torch.cuda.max_memory_allocated()/1048576))
        del inputs,nodes
    save(root/'03_optimization/chunk_check.json',results)
    print('checks',len(results),'max abs',max(row['max_abs'] for row in results),'changed top50',sum(not row['same_top50'] for row in results),'peak MiB',max(row['peak_mib'] for row in results))


if __name__=='__main__':
    check()

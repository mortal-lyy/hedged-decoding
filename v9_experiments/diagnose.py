import json
from verify import build, config, fixed, learned_features, order, same_features, train
from fixed import load, runs, work, read, root, save, fill

folder = root/'04_equivalence'
rows = [json.loads(line) for line in (folder/'orig_pairs.jsonl').read_text().splitlines()]
records = {record['id']:record for record in load(work/'data/proc/test_sub400.pkl')}
scores = load(runs/'scores_full_gte_test_s42.pkl')
ranks = load(runs/'rank/rank_test_s42.pkl')
report = []
for row in rows:
    if not row['mismatches']:
        continue
    key = row['qid']
    archive = read(root/'01_reproduction/full'/f'orig_{key}.json')
    record = records[key]
    score = scores[key]
    public = {name:record[name] for name in ('h','t','r','seed_ids','ent_labels')}
    build._G.update(recs={key:record},scores={key:score},rank={key:ranks[key]},n_prior=5)
    original = build.work((key,20))[1]
    newer = learned_features(public,score,ranks[key])
    equal = same_features(original,newer)
    build._G['rank'] = None
    base = build.work((key,20))[1]
    for method,budget in row['mismatches']:
        if method == 'fixed':
            first = fill(train.fixed_order(base,config[str(budget)]),score,budget)
            second = fixed(public,score,config[str(budget)],budget)
        elif method == 'lhd':
            first = fill(order(original),score,budget)
            second = fill(order(newer),score,budget)
        else:
            first = second = fill([],score,budget)
        prior = archive[method][str(budget)]
        report.append(dict(qid=key,method=method,budget=budget,features_equal=equal,local_order_equal=first==second,archive_set_equal=set(second)==set(prior['selected']),archive_hits=prior['hits'],local_hits=int(record['gold_mask'][second].sum()),local=second,previous=prior['selected']))
print('audited',len(rows),'issues',len(report),'local changes',sum(not item['local_order_equal'] for item in report),'archive set changes',sum(not item['archive_set_equal'] for item in report),'hit changes',sum(item['archive_hits']!=item['local_hits'] for item in report))
save(folder/'orig_diagnosis.json',report)

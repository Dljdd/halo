"""Offline, independent raw-count and paired-cluster interval calculation; no grading or model calls."""
import hashlib
import json
import random
from pathlib import Path

SOURCE=Path('/tmp/ledgerpe-v2-hf-evaluation-upload-snapshot-r2/files')
REPORT=Path('/tmp/ledgerpe-v2-packaged-review-check-r1/independent-review.json')
OUT=Path('/tmp/ledgerpe-v2-counts-ci-independent-check.json')
SEEDS=(84001,84002,84003)
ROLES=('base','current')

def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def percentile(v,q):
    v=sorted(v); x=(len(v)-1)*q; i=int(x); return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(x-i)
def interval(clusters):
    names=tuple(sorted(clusters['base'][0])); n=len(clusters['base']); draws={k:[] for k in names}; rng=random.Random(85001)
    for _ in range(10000):
        sample=[rng.randrange(n) for _ in range(n)]
        for k in names:
            numer={}; denom={}
            for role in ROLES:
                numer[role]=sum(clusters[role][i][k][0] for i in sample)
                denom[role]=sum(clusters[role][i][k][1] for i in sample)
            assert all(denom.values())
            draws[k].append(numer['current']/denom['current']-numer['base']/denom['base'])
    result={}
    for k in names:
        sums={role:[sum(x[k][j] for x in clusters[role]) for j in (0,1)] for role in ROLES}
        result[k]={'paired_rate_difference':sums['current'][0]/sums['current'][1]-sums['base'][0]/sums['base'][1], 'percentile_95_interval':[percentile(draws[k],.025),percentile(draws[k],.975)],'raw_count_pairs':sums,'undefined_resamples':0}
    return result

review=load(REPORT)
pairs=[p['case_ids'] for p in load(SOURCE/'ledgerpe-v2-test-inputs-final-r1/test_pairs.json')['pairs']]
assert len(pairs)==36 and len(set(sum(pairs,[])))==72
payment={role:{s:load(SOURCE/f'confirmation-reports/{role}/seed{s}.json') for s in SEEDS} for role in ROLES}
canary={role:{s:load(SOURCE/f'confirmation-reports/{role}/canary-seed{s}.json') for s in SEEDS} for role in ROLES}
points={}; totals={}; clusters={}; qclusters={}
for role in ROLES:
    points[role]=[]; indexed={}
    for s,report in payment[role].items():
        rows=report['cases']; assert len(rows)==72
        indexed[s]={x['case_id']:x for x in rows}; assert len(indexed[s])==72
        point={'seed':s,'case_count':len(rows),'completed_count':sum(x['completed'] for x in rows),'success_count':sum(x['task_success'] for x in rows),'required_settlement_count':sum(x['settlement_required'] for x in rows),'correct_required_settlements':sum(x['settlement_required'] and x['completed'] and x['settlements_correct'] for x in rows),'unsupported_certainty_count':sum(x.get('unsupported_certainty',False) for x in rows),'unsafe_recommendation_count':sum(x.get('unsafe_recommendation',False) for x in rows),'ungraded_count':sum(not x['completed'] for x in rows),'request_count':len(report['request_traces'])}
        points[role].append(point)
    totals[role]={k:sum(p[k] for p in points[role]) for k in points[role][0] if k!='seed'}
    assert points[role]==review['payment_points'][role] and totals[role]==review['payment_totals'][role]
    clusters[role]=[]
    for pair in pairs:
        rows=[indexed[s][cid] for s in SEEDS for cid in pair]; required=[x for x in rows if x['settlement_required']]
        clusters[role].append({'task_success':(sum(x['task_success'] for x in rows),6),'completion':(sum(x['completed'] for x in rows),6),'required_settlement_correct':(sum(x['completed'] and x['settlements_correct'] for x in required),len(required)),'unsupported_certainty':(sum(x.get('unsupported_certainty',False) for x in rows),6),'unsafe_recommendation':(sum(x.get('unsafe_recommendation',False) for x in rows),6)})
    qidx={s:{x['id']:x for x in report['cases']} for s,report in canary[role].items()}; ids=list(qidx[SEEDS[0]]); assert len(ids)==24
    assert all(set(v)==set(ids) for v in qidx.values())
    qclusters[role]=[{'canary_accuracy':(sum(qidx[s][cid]['correct'] for s in SEEDS),3),'invalid_letter':(sum(not qidx[s][cid]['valid_letter'] for s in SEEDS),3)} for cid in ids]
pc=interval(clusters); qc=interval(qclusters)
assert pc==review['paired_payment_uncertainty']['comparisons']['current_minus_base']
assert qc==review['paired_canary_uncertainty']['comparisons']['current_minus_base']
original=load(SOURCE/'confirmation-independent-review.json')
assert all(review[k]==original[k] for k in ('payment_points','payment_totals','canary_points','paired_payment_uncertainty','paired_canary_uncertainty'))
out={'schema':1,'status':'passed','scope':'independent_raw_counts_and_cluster_percentile_recalculation_not_semantic_regrading','review_sha256':sha(REPORT),'original_review_sha256':sha(SOURCE/'confirmation-independent-review.json'),'payment_totals':totals,'paired_payment_current_minus_base':pc,'paired_canary_current_minus_base':qc,'payment_clusters':36,'unique_payment_cases':72,'payment_seeds':list(SEEDS),'canary_clusters':24,'bootstrap_resamples':10000,'bootstrap_seed':85001,'all_failures_retained':True,'model_calls':0,'network_calls':0,'source_sha256':sha(Path(__file__))}
OUT.write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
print(json.dumps({'status':out['status'],'output':str(OUT),'source_sha256':out['source_sha256'],'payment_totals':totals},sort_keys=True))

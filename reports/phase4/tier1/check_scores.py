import csv,json,collections,math,statistics as st, numpy as np
from pathlib import Path
root=Path(__file__).parent
def read(name):
    return list(csv.DictReader((root/(name+'.csv')).open(encoding='utf-8-sig')))
def data(name):
    return json.loads((root/(name+'.json')).read_text(encoding='utf8'))
def arr(s,m,c):
    return np.array([by[s,m][k][c] for k in sorted(by[s,m])],dtype=float)
by=collections.defaultdict(dict)
for file in ('teacher_forced_nll','generation_scores'):
    for line in (root/(file+'.jsonl')).open(encoding='utf8'):
        row=json.loads(line)
        d=by[row['suite'],row['mode']]
        assert row['task_id'] not in d
        d[row['task_id']]=row
b=read('benchmark_summary')
assert len(b)==len(by)==71
for row in b:
    s,m=row['suite'],row['mode']
    assert set(by[s,m])==set(by[s,'A0']) and len(by[s,m])==int(row['n'])
    if s=='tf300':
        assert abs(arr(s,m,'mean_nll').mean()-float(row['mean_token_nll']))<1e-6
        assert abs(arr(s,m,'sum_nll').mean()-float(row['mean_sum_nll']))<1e-6
    else:
        assert arr(s,m,'correct').sum()==int(row['primary_correct'])
        if s=='aaii':
            assert arr(s,m,'diag_correct').sum()==int(row['strict_parser_correct'])
        assert arr(s,m,'forced').sum()==int(row['forced_close_count'])
print('Rows OK',sum(map(len,by.values())),collections.Counter(s for s,m in by))
checks=data('equivalence_checks')['mandatory_16_checks']
assert len(checks)==16 and all(checks.values())
sys=read('system_benchmark')
assert len(set((r['mode'],r['cache_state'],r['batch_size']) for r in sys))==44 and all(float(r['swap_delta_mib'])==0 for r in sys)
tests=read('statistical_tests')
for metric in ('tf300_sum_nll','tf300_token_nll','aaii128_primary','aaii128_strict_5tier','omni100_primary'):
    rows=sorted([r for r in tests if r['suite_metric']==metric and r['family']=='CONFIRMATORY_M16'],key=lambda r:float(r['raw_p']))
    adj=0
    for rank,r in enumerate(rows):
        p=float(r['raw_p'])
        adj=min(1,max(adj,p*(16-rank)))
        assert abs(adj-float(r['holm_p']))<1e-6,(metric,r['hypothesis_id'],adj,r['holm_p'])
        if not metric.startswith('tf'):
            s='aaii' if metric.startswith('aaii') else 'omni'
            col='diag_correct' if 'strict' in metric else 'correct'
            diff=arr(s,r['treatment'],col)-arr(s,r['control'],col)
            x,y=int(sum(diff>0)),int(sum(diff<0))
            exact=min(1,2*sum(math.comb(x+y,j) for j in range(min(x,y)+1))/2**(x+y))
            assert abs(exact-p)<1e-7
    print(metric,'completed contrasts',len(rows),'min Holm',rows[0]['holm_p'])
def flip(d):
    rng=np.random.default_rng(20261226)
    n=sum(np.count_nonzero(np.abs((rng.choice([-1.,1.],size=(1000,len(d)))*d).sum(axis=1))>=abs(d.sum())) for _ in range(100))
    return round((n+1)/100001,6)
for m in ('A0','F1'):
    d=arr('tf300','A4','sum_nll')-arr('tf300',m,'sum_nll')
    p=flip(d)
    print('A4 vs',m,d.mean(),p)
    assert p==(.00045 if m=='A0' else .00064)
a=lambda m:arr('aaii',m,'correct')
d=(a('F1')-a('B1'))-(a('A4')-a('A1'))
ci=np.quantile(d[np.random.default_rng(20261226).integers(0,len(d),size=(10000,len(d)))].mean(axis=1),[.025,.975])
p=flip(d)
print('I01',d.sum(),p,ci)
assert d.sum()==-14 and p==.04818 and np.allclose(ci,[-.2109375,-.0078125])

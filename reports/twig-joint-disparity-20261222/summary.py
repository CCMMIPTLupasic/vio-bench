from validate_ct import *
from math import prod
modes=['base','apply','joint','local','reset','offset','shared','sign','expect','shrink','allbase','alljoint']
rows=[]
def read(f):
    with open(f) as stream:return list(csv.DictReader(stream))
for config in ('repo','shift-0.5','shift+0.5'):
    for m in modes:
        if config!='repo' and m in ('local','reset','shared'):continue
        for n in routes:
            f=f'ct/{n}-{config}-{m}'
            r=read(f+'.csv')[0]
            z=np.load(f+'.npz');p=z['path']
            assert np.isfinite(p).all()
            np.testing.assert_array_equal(p[:,0],np.load(f'ct/{n}-repo-base.npz')['path'][:,0])
            r={k:r[k] for k in ('route','model','config','poses','paired','ape','p95','along10','across10')}
            ref=next(x for x in rows+[r] if x['config']==config and x['route']==n and x['model']=='base')
            assert r['paired']==ref['paired']
            r['pct']=100*(float(r['ape'])/float(ref['ape'])-1)
            rows.append(r)
        print(config,m,*[round(float(r['ape']),4) for r in rows[-4:]],round(100*(prod(1+r['pct']/100 for r in rows[-4:])**.25-1),3))
save('results',rows)
out=[]
for n in routes:
    for label in ('shadow','selection'):
        tracks=read(f'ct/{n}-{label}.csv')
        for s,m in sorted(set((r['support'],r['motion'])for r in tracks)):
            a=[r for r in tracks if (r['support'],r['motion'])==(s,m)]
            out.append(dict(route=n,control=label,motion=m,support=s,packets=len(a),mean_n=np.mean([int(r['n']) for r in a]),last_b=a[-1]['b'],last_s=a[-1]['s'],sd_b=a[-1]['sd']))
            if label=='selection':print(n,s,round(float(a[-1]['b']),3),round(out[-1]['mean_n']))
save('selection_summary',out)

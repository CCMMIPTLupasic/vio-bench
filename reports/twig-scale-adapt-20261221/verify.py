from filters import *
def read(name):
    with open(dst/(name+'.csv')) as f:return list(csv.DictReader(f))
rows=read('ape')+read('filters')+read('points')
starts=read('restart')
for r in starts:
    if float(r['fraction'])==0 and r['model']=='depth_constant':
        rows.append({k:r[k] for k in rows[0]})
for r in read('rates'):
    if float(r['q'])==.005:
        ref='depth_beta_kf' if r['kind']=='beta' else 'depth_constant'
        u=next(x for x in rows if x['route']==r['route'] and x['model']==ref)
        assert abs(float(u['ape'])-float(r['ape']))<1e-8
    else:rows.append({k:r[k] for k in rows[0]})
assert len(rows)==len(set((r['route'],r['model']) for r in rows))==35*7
old=read('../twig-scale-physics-20261221/ape')
for n in cams:
    sub=[r for r in rows if r['route']==n]
    assert len(set((x['poses'],x['paired']) for x in sub))==1
    base=float(next(x for x in old if x['route']==n and x['model']=='same')['ape'])
    for r in sub:
        r['delta_pct']=100*(float(r['ape'])/base-1)
    assert abs(float(next(x for x in sub if x['model']=='base')['delta_pct']))<1.e-6
    print(n,len(sub),sub[0]['paired'])
for r in read('../twig-scale-physics-20261221/reversal'):
    a=next(x for x in read('switch') if x['route']==r['route'] and x['model']=='base' and x['kind']=='step' and int(x['sign'])==(1 if float(r['fac_after'])<1 else -1) and int(x['fixed'])==(r['mode']=='fixed'))
    assert a['time']==r['time_to_three']
for n in cams:
    for frac in [0,.25,.5,.75]:
        subset=[r for r in starts if r['route']==n and float(r['fraction'])==frac]
        assert len(subset)==5 and len(set(x['paired'] for x in subset))==1
save('results.csv',rows)

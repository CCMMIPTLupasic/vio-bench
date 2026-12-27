from models import *
from summary import one
d=read('summary.csv')
assert len(d)==56
for n in routes:
    for mode in ['main','wide']:
        for name,count in [('gain',6),('ape',9)]:
            rows=read(n+'-'+mode+'-'+name+'.csv')
            assert len(rows)==count and all(np.isfinite(float(r['ape'])) for r in rows)
            assert len({(r['poses'],r['paired']) for r in rows})==1
        check=one(d,ds=n,points=100 if mode=='main' else 121,experiment='control')
        assert abs(float(check['checked'])-float(check['linear']))<2.e-7
        if n!='rosario':
            assert all(abs(float(check['checked'])-float(check[k]))<2.e-7 for k in models[1:])
angles=read('angles.csv')
for n in routes:
    for source in ['graph','pnp']:
        vals=[r for r in angles if r['ds']==n and r['source']==source and r['group']=='all']
        assert len(vals)==4 and len(set(r['n'] for r in vals))==1
print('Six paired routes, two point counts and angular holdouts verified')

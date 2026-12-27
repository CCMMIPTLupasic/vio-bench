from shape import *
from physics import gates
# Verify causality at two prefix cuts with no access to the rest of the samples.
for n in cams:
    c=dict(np.load(ROOT/f'cache/{n}.npz')); a=load(n);d=gates(c,a['stamps'],a['acc'])
    sig=signals(c,1.)
    for j in (len(c['s'])//3,2*len(c['s'])//3):
        part={k:x[:2*j+1 if k=='poses' else j] for k,x in c.items()}
        cut=a['stamps'].searchsorted(part['poses'][-1,0])
        short=gates(part,a['stamps'][:cut],a['acc'][:cut])
        for k in d:np.testing.assert_allclose(short[k],d[k][:j],equal_nan=True)
        for k,x in signals(part,1.).items():np.testing.assert_allclose(x,sig[k][:j])
    print(n,'prefix ok')
rows=[]
for file in ('ape','shape-ape','ratio-ape','memory-ape'):
    rows.extend(list(csv.DictReader(open(file+'.csv'))))
assert len(rows)==len(set((r['route'],r['model']) for r in rows))==7*19
for n in cams:
    subset=[r for r in rows if r['route']==n]
    assert len(set((r['paired'],r['poses']) for r in subset))==1
save('all-ape.csv',rows)

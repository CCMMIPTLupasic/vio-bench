from experiment import gaussian,N,M,dt,prior_bias
from naive import check
import numpy as np
import csv
check()
rng=np.random.default_rng(42)
wv=rng.uniform(.25,10,size=(N,M))
wg=rng.uniform(1,100,size=N)
z=rng.normal(size=wv.shape)
u,c=rng.normal(size=(2,N))
x,b,Px,Pe,Pb=gaussian(wv,wg,z,u,c)
J=np.column_stack([np.eye(N),dt*np.ones(N)])
H=np.diag(np.r_[wv.sum(1),prior_bias**-2])+np.einsum('ij,i,ik->jk',J,wg,J)
P=np.linalg.inv(H)
a=np.linalg.solve(H,np.r_[(wv*z).sum(1),0]+np.einsum('ij,i->j',J,wg*(u+c)))
np.testing.assert_allclose(np.r_[x,b],a,atol=1.e-10)
np.testing.assert_allclose(np.r_[Px,Pb],np.diag(P),atol=1.e-10)
np.testing.assert_allclose(Pe,np.einsum('ij,jk,ik->i',J,P,J),atol=1.e-10)
print("Schur posterior means and variances verified")
for f in ['toy','without_spike','constant']:
    with open(f+'.csv') as h:
        rows=list(csv.DictReader(h))
    assert len(rows)==350
    assert all(np.isfinite(float(v)) for r in rows for k,v in r.items() if k!='mode')
    assert all(float(r['change'])<1.e-6 for r in rows)
    def series(m,key='rmse'):
        a=[r for r in rows if r['mode']==m]
        assert [int(r['seed']) for r in a]==list(range(50))
        return np.array([float(r[key]) for r in a])
    print(f,'max slack',max(series('joint','max_slack')))
    for mode in ('fixed_no_slack','map','no_slack','joint','visual_only','gyro_only'):
        a=series(mode)
        ref=series('fixed_no_slack')
        print(mode, 'median', np.median(a).round(6), 'wins',sum(a<ref),'paired %',np.percentile(100*(a/ref-1),[25,50,75]).round(2))
with open('mixture.csv') as f: samples=list(csv.DictReader(f))
for task,wins in [('gyro_hf',20),('acc_hf',18)]:
    group=[r for r in samples if r['task']==task]
    assert len(group)==21 and sum(float(r['local_N_minus_L'])<0 for r in group)==wins
for task in ('rotation','velocity'):
    with open(task+'-cv.csv') as f:
        v={(r['route'],r['model']):float(r['nll']) for r in csv.DictReader(f) if r['hold']=='route' and r['features']=='all'}
    assert sum(value<v[k,'N'] for (k,m),value in v.items() if m=='L')==7
print('Earlier IMU and motion comparisons checked.')

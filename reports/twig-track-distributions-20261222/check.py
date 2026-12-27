import csv
import numpy as np
from distribution import routes,auc
z=dict(np.load('pairs.npz'))
p=z['fb']<.5
def tab(name):
    with open(name+'.csv')as f:return list(csv.DictReader(f))

def test_inputs():
    assert len(p)==127620 and np.isfinite(z['lk']).sum()==116143 and p.sum()==80417
    assert (p&z['ld']).sum()==7246
    assert np.isfinite(z['co']).all() and np.isfinite(z['lk'][p]).all()
    for n in routes:
        q=z['route']==n
        a=np.load('inputs/'+n+'.npz')
        assert len(a['time'])==84
        assert np.unique(np.c_[z['s'][q],z['id'][q],z['t'][q]],axis=0).shape[0]==q.sum()
        np.testing.assert_array_equal(z['fb'][q],a['fb'])
        np.testing.assert_allclose(z['d'][q],np.linalg.norm(a['lk']-a['coords'][:,0],axis=1))

def test_geometry():
    for mask in [p,np.isfinite(z['lk'])]:
        get=lambda k:z[k][mask]
        np.testing.assert_allclose(get('dc'),get('lk')-get('co'),atol=1e-4)
        np.testing.assert_allclose(np.hypot(get('da'),get('dc')),get('d'),atol=1e-4)
        np.testing.assert_allclose(.5*(get('co')+get('lk')),get('avg'),atol=1e-4)
    for k in ('co','lk','avg','last'):
        q=p&z['ld']
        np.testing.assert_allclose(z[k+'_epe'][q],np.hypot(z[k][q],z[k+'_along'][q]),atol=1.e-6)
def test_stats():
    for r in tab('distribution'):
        if r['sample']!='pass' or r['route']!='all':continue
        x=z[r['field']][p]
        np.testing.assert_allclose([float(r[j])for j in ('mae','std','q50','q95')],[abs(x).mean(),x.std(),*np.percentile(abs(x),[50,95])])
    for r in tab('sensitivity'):
        if r['mode']=='slerp':
            q=p&(z['route']==r['route'])
            np.testing.assert_allclose(abs(z['avg'][q]).mean(),float(r['mid_mae']),atol=1.e-5)
    assert len(tab('fits'))==108
def test_same_frame():
    for r in tab('within'):
        q=p&(z['route']==r['route'])
        v=abs(z[r['field']][q])>2
        np.testing.assert_allclose(auc(z['d'][q],v),float(r['pooled']))
        assert int(r['mixed'])<=int(r['pairs'])
        assert .5<float(r['within'])<=1
def test_nav():
    t=tab('trajectory')
    for n in routes:
        r=[j for j in t if j['route']==n]
        assert len(r)==3 and len(set(j['N']for j in r))==1 and all(j['frames']=='84'for j in r)
    a={m:np.array([float(r['ape'])for r in t if r['method']==m])for m in ('mid','ct','switch')}
    assert (a['mid']<a['ct']).sum()==5 and (a['switch']<a['mid']).sum()==5

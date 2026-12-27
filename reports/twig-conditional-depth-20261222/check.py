from run import *
from summarize import read,splits
from conditional import fit,samples
def test_holdout(monkeypatch):
    monkeypatch.chdir(ROOT/'first')
    models=json.loads(Path('models.json').read_text())
    for n in names:
        for m in models[n]:assert set(m['train'])==set(names)-{n}
        a=load(n);ok,u,c,v=features(a)
        np.testing.assert_allclose(abs(c[ok]),transverse(a)[ok])
        a.pop('gt')
        for x,y in zip((ok,u,c,v),features(a)):np.testing.assert_allclose(x,y,equal_nan=True)
        adj=a['nn'];rows=np.where(adj>=0)
        assert np.all(a['obs'][adj[rows],0]!=a['id'][rows[0]])
def test_along():
    u=np.array([[.6,.8],[-1.,0.],[0,0]])
    alpha=np.array([.3,.7,1])
    W=whitening(u,alpha)
    n=u[:,::-1]*[1,-1]
    np.testing.assert_allclose(np.einsum('nij,nj->ni',W,n),n)
    np.testing.assert_allclose(np.einsum('nij,nj->ni',W,u),alpha[:,None]*u)
    np.testing.assert_allclose(W[2],np.eye(2))
def test_paired():
    for s in splits:
        rows=read(s+'/out')+read(s+'/shifts')
        assert len(rows)==36
        for n in names:
            r=[x for x in rows if x['route']==n]
            assert len({x['method'] for x in r})==6 and len({x['frames'] for x in r})==1
            assert all(float(x['step'])<1.e-5 and float(x['cost'])<=float(x['initial']) and np.isfinite(float(x['ape'])) for x in r)
            original=next(x for x in read(s+'/shared') if x['method']=='shared_shift' and x['route']==n)
            np.testing.assert_allclose(float(r[0]['ape']),float(original['ape']),atol=1.e-6)

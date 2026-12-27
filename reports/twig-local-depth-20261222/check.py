from depth import *
def test_self_exclusion():
    a=inputs('sand');ix,s=supports(a)
    for k in ('near','far','whole'):
        nn=s[k];r,c=np.where(nn>=0)
        assert np.all(nn[r,c]!=ix[r])
        o=a['obs'];p=a['points'][o[:,0].astype(int)]
        assert np.all(p[nn[r,c],0]==p[ix[r],0])
        assert np.all(o[nn[r,c],1]==o[ix[r],1])
    target=ix[0]
    pick=a['obs'][ix,0]==a['obs'][target,0]
    c=triangulate(a,ix[pick],s['near'][pick])
    a['points'][int(a['obs'][target,0]),3]=0
    z=triangulate(a,ix[pick],s['near'][pick])
    np.testing.assert_allclose(c,z)
def test_triangulation():
    rng=np.random.default_rng(42)
    f=520.;fb=60.;pp=np.array([320,200])
    pix=pp+rng.normal(0,23,(12,2));rho=rng.uniform(.025,.16,12)
    z=np.c_[(pix-pp)/f,np.ones(len(pix))]+rho[:,None]*[.2,.1,-.4]
    target=z[:,:2]/z[:,2:]*f+pp
    a=dict(points=np.c_[np.zeros(12),pix,rho,np.ones(12)],obs=np.c_[np.arange(12),np.ones(12),target,np.zeros(12)],
        gyro=Rotation.identity(2),K=np.array([[f,0,320],[0,f,200],[0,0,1.]]),fxB=fb)
    a['points'][0,3]=0
    ix=np.array([0]);nn=np.arange(1,12)[None,:]
    coef=triangulate(a,ix,nn)
    assert np.isclose(combine(a,ix,coef)['raw'][0],fb*rho[0])
    a['obs'][:,2:4]=pix
    assert np.isnan(combine(a,ix,triangulate(a,ix,nn))['raw'][0])
def test_points():
    d=dict(np.load('points.npz'))
    valid=(d['A']>1.e-10)&(d['stereo']>0)&np.isfinite(d['ref'])
    assert valid.sum()==1054
    np.testing.assert_allclose(d['raw'][valid],d['raw9'][valid])
    lo,hi=np.minimum(d['raw'],d['stereo']),np.maximum(d['raw'],d['stereo'])
    assert (d['fused'][valid]>=lo[valid]-1e-10).all() and (d['fused'][valid]<=hi[valid]+1e-10).all()

def test_graph_and_agreement():
    import csv
    rows=list(csv.DictReader(open('graph_nav.csv')))
    assert len(rows)==24
    for name in names:
        block=[r for r in rows if r['route']==name]
        assert len(block)==4 and len({r['frames'] for r in block})==1
        assert all(float(r['step'])<1.e-5 for r in block)
    x=list(csv.DictReader(open('agreement.csv')))
    for group in ('car','spot',*names):
        b=[r for r in x if r['group']==group and r['method']=='shared']
        assert len(b)==3
        for key in ('N','bad'):assert int(b[0][key])==sum(int(r[key])for r in b[1:])

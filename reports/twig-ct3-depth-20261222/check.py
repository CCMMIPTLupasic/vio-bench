from common import *
from attribution import optim
import csv
def rows(name):
    with open(name+'.csv')as stream:return list(csv.DictReader(stream))
def test_reference():
    for key in ['pathA','pathB']:
        a=read(key)
        patches=np.load('inputs/'+key+'-depth.npz')
        assert abs(patches['dt']).max()<.051
        assert np.isfinite(patches['patches']).all()
        assert patches['patches'].shape==(len(a['count']),3,9)
        np.testing.assert_array_equal(np.isfinite(np.load('inputs/'+key+'-independent.npz')['xy'][:,0]),np.load('inputs/'+key+'-masks.npy')[:,2])
def test_patch():
    d=np.array([[0,0,0,4,4,4,4.2,4.2,4.2],[0,0,0,0,0,4,4,4,4],[4]*8+[6],[0]*9])
    np.testing.assert_allclose(patch(d),[4.1,0,0,0])
def test_scale():
    x=np.arange(12.).reshape(6,2)
    assert abs(optim(x*.75,x,np.ones(6))-.75)<1.e-9
    for r in rows('attribution'):
        if r['depth']=='lidar' and r['tracker']=='ideal':assert abs(float(r['k'])-1)<1.e-8
    for r in rows('factorial'):
        if r['depth']=='lidar' and r['tracker']=='ideal':assert float(r['ape'])<1.e-7
def test_old_and_new():
    for r in rows('replace'):
        if r['group']=='full' and r['method'] in ('first','latest'):
            ref={'pathA':{'first':7.9394488,'latest':8.5802205},'pathB':{'first':3.0486003,'latest':3.2578645}}
            np.testing.assert_allclose(float(r['ape']),ref[r['key']][r['method']],atol=1.e-5)
        if r['group']=='matched_fb' and r['method']!='KLT':
            for n,m,field in [('selection','fb','method'),('threshold','0.50','rule')]:
                u=next(q for q in rows(n)if q['key']==r['key']and q['tracker']==r['method']and q[field]==m)
                np.testing.assert_allclose(float(r['ape']),float(u['ape']),atol=1.e-7)
                assert int(r['frames'])==int(u['frames'])==dict(pathA=204,pathB=84)[r['key']]
def test_convergence():
    for name in ['selection','threshold','factorial','replace']:
        for r in rows(name):
            assert float(r['maxstep'])<1.e-5 and np.isfinite(float(r['ape']))

from graph import *
from model import predict,gls
from scipy.spatial.transform import Rotation
from split import project
import csv
def test_constant():
    K=np.full((4,4),.8)+.2*np.eye(4)
    q,v=gls(K)
    np.testing.assert_allclose(q,np.full(4,.25))
    np.testing.assert_allclose(v,.85)
    xy=np.full((1,6,2),np.nan);xy[0,:2]=[12.,4.]
    pred,s,df=predict({4:(K,np.zeros((4,2)))},xy,np.array([2]),np.array([4]),np.array([[1,3,0,0,0,0]]))
    np.testing.assert_allclose(pred['gls'],xy[:,0])
    np.testing.assert_allclose(s,[.9*4/6])
def test_translation():
    rng=np.random.default_rng(42)
    pos=np.array([[0,0,0],[.4,.1,.2],[.6,.15,.45]])
    R=Rotation.from_rotvec([[0,0,0],[.1,0,0],[0,.1,.2]])
    i=np.array([0,0,1]);j=np.array([1,2,2]);ix=np.repeat(np.arange(3),50)
    xyz=rng.normal(size=(len(ix),3))+[0,0,6]
    a=R[i[ix]].inv().apply(xyz-pos[i[ix]])
    b=R[j[ix]].inv().apply(xyz-pos[j[ix]])
    x=(R[j[ix]].inv()*R[i[ix]]).apply(a/a[:,2:])
    y=b/b[:,2:]
    q,_,_=solve(i,j,3,ix,x,y,R,1/a[:,2],np.array([530,530]),np.ones(len(ix)))
    np.testing.assert_allclose(q,pos,atol=1.e-10)
def test_projection():
    z=project(np.array([[2.,0]]),np.array([[4.,7.]]),np.array([[0.,0.,1.]]),np.ones(2),lambda x:x)
    np.testing.assert_allclose(z,[[2.,7.]])
def test_inputs():
    assert read('ct3')['meta']['prediction'].max()<read('hold')['meta']['source'].min()
    for key in ['ct3','hold','inclusive','pathA','pathB']:
        a=read(key)
        np.testing.assert_array_equal(np.isfinite(a['coords']).all(2),a['stamp']>=0)
        np.testing.assert_array_equal(a['stamp'].max(1),a['meta']['prediction'])
        if 'rho' in a:
            assert np.isnan(a['meta']['GT_epipolar_error_px']).all()
            assert np.isfinite(a['rho']).all()
def test_baseline():
    with open('axes.csv') as f:
        d={r['method']:float(r['mean'])for r in csv.DictReader(f) if r['key']=='hold' and r['rotation']=='gyro'}
    np.testing.assert_allclose([d['latest'],d['first']],[.351257597,.312736307],atol=1.e-7)
    with open('trajectory.csv') as f:
        rows=list(csv.DictReader(f))
        assert len(rows)==28 and all(float(r['maxstep'])<1.e-5 for r in rows)
    with open('controls.csv') as f:
        for r in csv.DictReader(f):
            if r['test']=='primary' and 'only' not in r['method']:
                result=next(t for t in rows if t['rotation']=='gyro' and (t['key'],t['method'])==(r['key'],r['method']))
                np.testing.assert_allclose(float(r['ape']),float(result['ape']),atol=1.e-8)

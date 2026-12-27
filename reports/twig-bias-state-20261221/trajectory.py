from experiment import load,metrics,run,get_weights,validate,ROUTES,save,ProcessPoolExecutor,np
from native.gyro_tilt import GyroTilt
from native.turn_consensus import TurnConsensus
from native.gravity_window import GravityWindow
from scipy.spatial.transform import Rotation as R
def poses(a,inc,turn=None):
    if turn is None:turn=TurnConsensus()
    tilt=GyroTilt(speed_mps=3.)
    gravity=GravityWindow(a['stamps'],a['acc'],observer=True)
    turn.turns.extend(R.from_rotvec(x) if np.isfinite(x).all() else None for x in inc)
    out=[];trace=[]
    for i,(before,raw,gy) in enumerate(zip(a['pre'],a['native'],a['gyro'])):
        turn.push(raw)
        v=tilt.advance(before,gy[:4],bool(gy[4]),gravity.acc.impulse)
        u=turn.advance(v,bool(gy[4]),gravity.acc.impulse)
        out.append(gravity.advance(u,gy[:4],bool(gy[4])).copy())
        trace.append(turn.angle)
    assert not turn.turns
    return np.array(out),np.array(trace)
def test(n):
    a,g,t,z=load(n);ref=dict(np.load('inputs/'+n+'-ref.npz'))
    truth=dict(np.load('inputs/'+n+'-auto.npz'))
    w=get_weights(t,z)
    variants=dict(np.load('result/'+n+'-angles.npz'))
    variants['none']=np.full_like(variants['base'],np.nan)
    results=[];data={}
    for m,inc in variants.items():
        u,trace=poses(ref,inc)
        path=run(dict(a,poses=u),t,truth['target'],w)
        if m=='base':
            np.testing.assert_allclose(a['poses'],u,atol=1.e-7)
            validate(path,truth['p'])
        out=metrics(n,m,ref,path)
        if m=='base':base=out['ape']
        results.append(dict(out,relative=100*(out['ape']/base-1),valid=np.isfinite(inc[:,0]).sum(),angle=np.rad2deg(trace[-1])))
        data[m]=path;data[m+'_angle']=np.rad2deg(trace)
    print(n,[(r['model'],round(r['relative'],3)) for r in results],flush=True)
    np.savez_compressed('result/'+n+'-traj.npz',**data)
    return results
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save('trajectory.csv',sum(pool.map(test,ROUTES),[]))

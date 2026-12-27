from stress_eval import dataset,load,get_weights,packet_features,FB,bank,poses,run,score,independent,adjust
from test_memory import AdaptivePrior,temporal
from trials import *
from scipy.spatial.transform import Rotation as R
def task(n):
    v,ref=dataset(n)
    a,g,t,z=load(n);w=get_weights(t,z)
    o=dict(np.load('inputs/'+n+'-obs.npz'))
    groups=np.split(o['rows'],o['cut'][:-1])
    out=[]
    meas,raw,c=data(n)
    cfg=json.load(open('memory.json'))
    axis=np.load('result/'+n+'-measurement.npz')['axis']
    for gain in [-.01,.01]:
        other,inc=adjust(ref,v['base'],gain)
        _,weighted=adjust(ref,v['softpoint'],gain)
        valid=np.isfinite(meas['z'])
        u=meas['z'].copy()
        delta=R.from_rotvec(weighted[valid])*R.from_rotvec(raw[valid]).inv()
        u[valid]=np.rad2deg((delta.as_rotvec()*axis[valid]).sum(1)/meas['dt'][valid])
        k=temporal(dict(meas,z=u),c,**cfg)[:,1]
        for tag,policy in [('continuous',RobustTurn(rate_correction=value())),('hybrid',AdaptivePrior(k))]:
            us,_=poses(other,inc,policy)
            h=np.array([packet_features(us[2*l:2*l+3],groups[l],o['K'],o['T'],FB[n]) for l in range(len(t)-1)])
            inp=dict(a,poses=us)
            path=run(inp,t,np.clip(bank(inp,h,t)[0][:,-2],-.2,.2),w)
            m=score(ref,path);cnt,ape=independent(ref,path)
            assert cnt==m['paired'] and abs(ape-m['ape'])<1.e-6
            out.append(dict(route=n,model=tag,gain=gain,**m))
        print(n,gain,np.round([r['ape'] for r in out[-2:]],5),flush=True)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:save('stress_prob.csv',sum(pool.map(task,['sand','ponds','city','m3ed','summer','winter','rosario']),[]))

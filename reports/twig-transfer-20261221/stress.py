"""Inject matched multiplicative error only in observations of the extra turn module."""
from trajectory import *
from model import Model
def adjust(ref,inc,gain):
    # Apply the same small, signed rotation to both sources in the local body coordinates.
    raw=ref['native'].copy()
    rot=R.from_quat(raw[:,4:])
    rv=(rot[:-1].inv()*rot[1:]).as_rotvec()
    delta=R.from_rotvec(gain*rv)
    chain=[rot[0]]
    for x in delta*R.from_rotvec(rv):chain.append(chain[-1]*x)
    raw[:,4:]=R.concatenate(chain).as_quat()
    out=inc.copy()
    valid=np.isfinite(out[:,0])
    out[valid]=(delta[:len(inc)][valid]*R.from_rotvec(out[valid])).as_rotvec()
    return dict(ref,native=raw),out
def test_stress(n):
    a,g,t,z=load(n);ref=dict(np.load('inputs/'+n+'-ref.npz'))
    target=np.load('inputs/'+n+'-auto.npz')['target']
    w=get_weights(t,z)
    inc=np.load('result/'+n+'-angles.npz')['base']
    rows=[]
    for gain in [0.,-.005,.005,-.01,.01]:
        other,alt=adjust(ref,inc,gain)
        for tag,policy in [('base',TurnConsensus()),('double',Model('cauchy',1.)),('gauss',Model('gauss',1.)),('student',Model('student',1.))]:
            u,trace=poses(other,alt,policy)
            p=run(dict(a,poses=u),t,target,w)
            if gain==0.:
                if tag=='base':validate(p,np.load('inputs/'+n+'-auto.npz')['p'])
                else:validate(p,np.load('result/'+n+'-model.npz')[('cauchy' if tag=='double' else tag)+'1.0_out'])
            h=metrics(n,tag,ref,p)
            rows.append(dict(h,gain=gain,angle=np.rad2deg(trace[-1])))
    print(n,np.round([r['ape'] for r in rows],4).reshape(-1,4),flush=True)
    save('result/'+n+'-stress.csv',rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:save('stress.csv',sum(pool.map(test_stress,['sand','ponds','city','m3ed','summer','winter','rosario']),[]))

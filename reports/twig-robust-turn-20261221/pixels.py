"""Perturb rays and angular observations together. Refit all KLT consumers after graph and local pre-pose."""
from full import *
from stress import adjust
from partition import by_group
from native.metric_stereo import StereoGuard
def rotate(v,K,angle):
    if not len(v):return v
    f=K.diagonal()[:2];c=K[:2,2]
    xyz=R.from_rotvec(angle).apply(np.c_[(v-c)/f,np.ones(len(v))])
    return xyz[:,:2]/xyz[:,2:]*f+c
def test(n):
    a,g,t,z=load(n);ref=dict(np.load('inputs/'+n+'-ref.npz'))
    o=dict(np.load('inputs/'+n+'-obs.npz'))
    inc=np.load('result/'+n+'-angles.npz')['base']
    raw=R.from_quat(ref['native'][:,4:])
    axis=(raw[:-1].inv()*raw[1:]).as_rotvec()
    groups=np.split(o['rows'].astype(float),o['cut'][:-1])
    C=R.from_matrix(o['T'][:3,:3])
    rows=[]
    for gain in [0.,-.01,.01]:
        other,_=adjust(ref,inc,gain)
        guard=StereoGuard(FB[n]);guard.turns=[]
        signals=z.copy();targets=[];klt=[];changed=[]
        rng=np.random.default_rng(421);dist=[]
        for j in range(len(t)-1):
            v=groups[j].copy()
            values=[]
            for i in [0,1]:
                k=2*j+i
                for orientation in [1,-1]:
                    mask=(v[:,0]==(i if orientation==1 else i+1))&(v[:,1]==(i+1 if orientation==1 else i))
                    # In the previous camera the extra body rotation acts on the reverse target.
                    # For a forward map conjugate through the original incremental rotation.
                    theta=-orientation*gain*C.inv().apply(axis[k])
                    if gain and mask.any():
                        xy=v[mask,4:6]
                        q=rotate(xy,o['K'],theta)
                        dist.extend(np.linalg.norm(q-xy,axis=1));v[mask,4:6]=q
                q=v[(v[:,0]==i)&(v[:,1]==i+1)&(v[:,6]>0.)&np.isfinite(v).all(1)]
                values.append(by_group(q,o['K'],rng))
            signals[j,:,:2]=np.sqrt(np.sum(np.square(values),axis=0)/2.)
            targets.append(guard.update(v,o['t'][2*j:2*j+3],o['stamps'],o['rates'],o['T'],o['K'])[1])
            klt.extend([np.full(3,np.nan) if r is None else r.as_rotvec() for r in guard.turns])
            changed.append(v)
        w=get_weights(t,signals);klt=np.array(klt)
        if not gain:
            np.testing.assert_allclose(w,get_weights(t,z),atol=1.e-7)
            np.testing.assert_allclose(targets,a['s'],atol=1.e-7)
            np.testing.assert_allclose(klt,inc,atol=1.e-7)
        vals=[]
        for tag,policy in [('base',TurnConsensus()),('gauss',Model('gauss',1.)),('local',Shared('local',value()))]:
            us,tr=poses(other,klt,policy)
            h=np.array([packet_features(us[2*l:2*l+3],v,o['K'],o['T'],FB[n]) for l,v in enumerate(changed)])
            inp=dict(a,poses=us,s=np.array(targets))
            est=np.clip(bank(inp,h,t)[0][:,-2],-.2,.2)
            path=run(inp,t,est,w)
            m=score(ref,path);cnt,v=independent(ref,path)
            assert m['paired']==cnt and abs(m['ape']-v)<1.e-6
            if not gain:
                comp=np.load('inputs/'+n+'-auto.npz')['p'] if tag=='base' else np.load('result/'+n+'-check.npz')[tag]
                validate(path,comp)
            vals.append(v)
            rows.append(dict(route=n,model=tag,gain=gain,pixel95=np.percentile(dist,95) if dist else 0.,**m))
        print(n,gain,np.round(vals,4),flush=True)
    save('result/'+n+'-pixel.csv',rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:save('pixels.csv',sum(pool.map(test,['sand','ponds','city']),[]))

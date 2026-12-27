from replay_transfer import *
from analyze_transfer import yaw
def test(n):
    v,ref=dataset(n)
    t=ref['pre'][:,0];G,p,u,ok=reference(n,t)
    both=ok[1:]&ok[:-1]
    inc=v['gt'].copy()
    inc[both]=(G[:-1].inv()*G[1:]).as_rotvec()[both]
    out={}
    for tag,mode in [('all_gt','normal'),('force_gt','direct')]:
        us,tr=poses(ref,inc,RobustTurn(rate_correction=value(),mode=mode))
        out[tag+'_us']=us;out[tag+'_angle']=tr
    np.savez_compressed('oracle/'+n+'.npz',**out)
    return run_one(n,source='oracle',dest='paths_gt')
def break_down(n):
    v,ref=dataset(n)
    t=ref['pre'][:,0];G,p,u,ok=reference(n,t)
    a=np.load('cache/'+n+'.npz')
    e=R.from_quat(a['base_tilt'][:,4:])
    gt=G[:-1].inv()*G[1:]
    valid=ok[1:]&ok[:-1]
    res=[]
    for tag,good in [('all',valid),('used',valid&v['ok_base']),('missed',valid&~v['ok_base'])]:
        if not good.any(): continue
        x=(G[:-1]*e[:-1].inv()*e[1:]*G[1:].inv()).as_rotvec()
        err=np.rad2deg(np.einsum('ij,j->i',x[good],u))
        res.append(dict(route=n,model=tag,count=int(good.sum()),signed=err.sum(),absolute=abs(err).sum(),rmse=np.mean(err**2)**.5))
    return res
if __name__=='__main__':
    save('coverage.csv',sum(map(break_down,ROUTES[:4]),[]))
    for f in ('oracle','paths_gt'):Path(f).mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2)as pool:save('oracle.csv',sum(pool.map(test,ROUTES[:4]),[]))

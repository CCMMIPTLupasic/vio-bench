"""GT used for offline tests only. Replace one component of an image correspondence."""
from angles import *
from scipy.spatial.transform import Slerp
from replay import save
from scipy.interpolate import interp1d
def reference(n,t):
    a=dict(np.load('inputs/'+n+'-ref.npz'));g=a['gt']
    interp=Slerp(g[:,0],R.from_quat(g[:,4:8]))
    st=a['stamps']; keep=(st>=max(t[0],g[0,0]))&(st<=min(t[-1],g[-1,0]))
    up=interp(st[keep]).apply(a['acc'][keep]).mean(0);up/=np.linalg.norm(up)
    good=(t>=g[0,0])&(t<=g[-1,0]);tc=np.clip(t,g[0,0],g[-1,0])
    return interp(tc),interp1d(g[:,0],g[:,1:4],axis=0)(tc),up,good
def net(seq,G,up):
    r=R.identity()
    for q in seq:r=r*q
    delta=G[-1].inv()*G[0]*r
    v=delta.as_quat()
    return (np.rad2deg(2*np.arctan2(G[-1].inv().apply(up)@v[:3],v[3]))+180)%360-180
def parts(v,K,rel,disp):
    # For varying inverse depth h the point is pi(rel*ray + disp*h)
    rays=np.column_stack(((v[:,2:4]-K[:2,2])/np.diag(K)[:2],np.ones(len(v))))
    p=np.einsum('ij,kj->ik',rel.apply(rays),K);delta=np.einsum('ij,j->i',K,disp)
    pure=p[:,:2]/p[:,2:]
    q=p+delta*v[:,6,None];meas=q[:,:2]/q[:,2:]
    e=v[:,4:6]-meas
    line=meas-pure
    length=np.linalg.norm(line,axis=1)
    unit=line/np.maximum(length[:,None],1.e-10)
    parallel=(unit*e).sum(1)[:,None]*unit
    cross=e-parallel
    norms=lambda x:np.linalg.norm(x,axis=1)
    arr=np.c_[norms(v[:,4:6]-v[:,2:4]),1/v[:,6],length,norms(cross),norms(parallel),norms(e)]
    high=np.zeros(len(v),bool);high[arr[:,0].argsort()[int(.75*len(v)):]]=True
    out={}
    for name,error in [('exact',e),('fix_cross',cross),('fix_along',parallel),('fix_high',e*high[:,None]),('high_cross',cross*high[:,None]),('high_along',parallel*high[:,None])]:
        z=v.copy();z[:,4:6]-=error;out[name]=z
    return arr,high,out
def task(n):
    D,K,T,C,t,obs=setup(n)
    G,pos,up,good=reference(n,t)
    cam=G*C;pos=pos+G.apply(T[:3,3])
    ori=dict(np.load('result/'+n+'-angles.npz'))
    steps=np.rad2deg(np.einsum('ij,j->i',(G[1:]*G[:-1].inv()).as_rotvec(),up))
    dur=round(20/np.median(np.diff(t)))
    if n=='sand':s,h=[np.argmin(abs(t-u)) for u in (67,87)]
    else:
        cand=np.flatnonzero(good[:-dur]&good[dur:])
        s=cand[np.argmax(abs(np.convolve(steps,np.ones(dur),'valid')[cand]))];h=s+dur
    rows=[];stats=[];acts=[]
    for k in range(s,h):
        U,pts=pairs(k,D,T,t,obs)
        raw=C*R.from_matrix(U).inv()*C.inv()
        variants={'raw':raw, **{m:R.from_rotvec(x[k]) if np.isfinite(x[k]).all() else None for m,x in ori.items()}}
        mut=[];data=[]
        for i,j,v in [(k,k+1,pts[0]),(k+1,k,pts[1])]:
            a,top,u=parts(v,K,cam[j].inv()*cam[i],cam[j].inv().apply(pos[i]-pos[j]))
            data.append(np.c_[a,top]);mut.append(u)
        if variants['base'] is not None:
            stats.append(np.vstack(data))
            for tag in mut[0]:variants[tag]=oriented(U,[v[tag] for v in mut],K,C,FB[n])
        acts.append(variants)
    names=list(max(acts,key=len))
    print(n,t[s],t[h],steps[s:h].sum(),flush=True)
    ans=[]
    for name in names:
        good=np.array([v.get('base') is not None and v.get(name) is not None for v in acts])
        def error(tag):
            return net([v[tag] if ok else v['raw'] for v,ok in zip(acts,good)],G[s:h+1],up)
        ans.append(dict(route=n,start=t[s],end=t[h],turn=steps[s:h].sum(),steps=h-s,model=name,common=good.sum(),base=error('base'),yaw=error(name)))
    x=np.vstack(stats)
    for high in [False,True]:
        z=x[x[:,-1]==high]
        row=dict(route=n,top=int(high),count=len(z))
        for i,key in enumerate(['flow','distance','parallax','cross','along','norm']):
            row[key]=np.median(z[:,i]);row[key+'90']=np.percentile(z[:,i],90)
        rows.append(row)
    return rows,ans
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        a,b=zip(*pool.map(task,ROUTES[:4]));save('components.csv',sum(a,[]));save('substitution.csv',sum(b,[]))

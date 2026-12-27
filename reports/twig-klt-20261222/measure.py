from gravity import *
from angular import camera_rotation
from angles import oriented
from geometry_klt import observe_pair
CAL=['long','penno','penno_night','hall_day','hall_night','ritten']
EXTRA=CAL+['spot_easy','spot_hard']
def per_pair(b,pre,raw,inc,axis,groups,K,T):
    t=b[:,0];B=R.from_quat(b[:,4:]);C=R.from_matrix(T[:3,:3])
    cam=B*C;p=b[:,1:4]+B.apply(T[:3,3])
    dt=np.diff(t);u=axis[:-1]
    good=np.isfinite(raw).all(1)&(dt>0)&(dt<1)
    g=R.from_rotvec(np.nan_to_num(raw))
    v=R.from_rotvec(np.nan_to_num(inc))
    speed=np.linalg.norm(np.diff(pre[:,1:4],axis=0),axis=1)/dt
    diff=angle(B[:-1]*g*B[1:].inv(),u)
    turn=np.sum(g.as_rotvec()*B[:-1].inv().apply(u),axis=1)
    base=angle(B[:-1]*v*g.inv()*B[:-1].inv(),u)
    base[~np.isfinite(inc).all(1)]=np.nan
    offsets=cam[:-1].inv().apply(np.diff(p,axis=0));up=cam[:-1].inv().apply(u)
    rel=C.inv()*g*C
    epi,far=np.array([observe_pair(groups[i//2],i%2,K,rel[i],offsets[i],up[i])for i in range(len(t)-1)]).T
    P=R.from_quat(pre[:,4:])
    pre_diff=angle(P[:-1]*g*P[1:].inv(),P[:-1].apply(B[:-1].inv().apply(u)))
    return dict(pre_diff=pre_diff,dt=dt,u=u,speed=speed,good=good,diff=diff,turn=turn,base=base,epi=epi,far=far)
def extra_data(n):
    ref=dict(np.load(OLD/f'extra/{n}.npz'));b=ref['pre'];K=ref['K'];T=ref['T'];C=R.from_matrix(T[:3,:3])
    groups=np.split(ref['rows'].astype(float),ref['cut'][:-1])
    raw=[];inc=[]
    for i,(l,r) in enumerate(zip(b[:-1,0],b[1:,0])):
        H=camera_rotation(l,r,ref['stamps'],ref['rates'],T)
        U=None
        if H is not None:
            v=groups[i//2];j=i%2
            both=[v[(v[:,0]==s)&(v[:,1]==t)]for s,t in [(j,j+1),(j+1,j)]]
            U=oriented(H,both,K,C,ref['fb'])
        raw.append((C*R.from_matrix(H).inv()*C.inv()).as_rotvec() if H is not None else np.full(3,np.nan))
        inc.append(U.as_rotvec() if U is not None else np.full(3,np.nan))
    return ref,b,np.array(raw),np.array(inc),groups,K,T
def labels(b,raw,ref):
    t=b[:,0];gt=ref['gt'];F=Slerp(gt[:,0],R.from_quat(gt[:,4:]))
    st=ref['stamps'];valid=(st>=max(t[0],gt[0,0]))&(st<=min(t[-1],gt[-1,0]))
    u=unit(F(st[valid]).apply(ref['acc'][valid]).mean(0))
    G=F(t.clip(gt[0,0],gt[-1,0]))
    error=angle(G[:-1]*R.from_rotvec(np.nan_to_num(raw))*G[1:].inv(),u)
    error[(t[:-1]<gt[0,0])|(t[1:]>gt[-1,0])]=np.nan
    return error
def make(n):
    if n in EXTRA:
        ref,b,raw,inc,groups,K,T=extra_data(n)
    else:
        w=Replay(n,[421]);ref,b,raw,groups,K,T=w.ref,w.b,w.raw,w.groups,w.K,w.T
        inc=np.load(OLD/f'result/{n}-angles.npz')['base']
    z=per_pair(b,ref['pre'],raw,inc,axes(ref,b)['comp'],groups,K,T)
    np.savez_compressed('signals/'+n+'.npz',**z)
    if n in EXTRA+FOUR:np.save('signals/'+n+'-judge.npy',labels(b,raw,ref))
    print(n,len(z['dt']),[int(np.isfinite(z[k]).sum())for k in ['base','epi','far']],flush=True)
if __name__=='__main__':
    Path('signals').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3)as pool:list(pool.map(make,EXTRA+ALL))

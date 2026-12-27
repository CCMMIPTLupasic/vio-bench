"""Diagnostic hypotheses using masks manually defined on the UCity intersection, never in the method."""
from compare_diag import *
from angles import setup,pairs,oriented,FB
from reestimate import residual
def roof(v,k):
    x,y=v[:,2:4].T
    # Envelope around car, with small amount of surrounding road and shadow.
    left=np.interp(k,[790,796,800],[403,394,411])
    right=np.interp(k,[790,796,800],[588,553,560])
    top=np.interp(k,[790,796,800],[231,227,233])
    bottom=np.interp(k,[790,796,800],[355,339,337])
    return (x>left)&(x<right)&(y>top)&(y<bottom)
def test(reps=100):
    n='city';D,K,T,C,t,obs=setup(n)
    v=both(n)
    pre=np.load('inputs/'+n+'-ref.npz')['pre']
    rot=R.from_quat(pre[:,4:]);cam=rot*C;p=pre[:,1:4]+rot.apply(T[:3,3])
    G,_,up,valid=reference(n,t)
    starts=range(790,800)
    rs=np.random.default_rng(20261221)
    a=[];stats=[];tracks=[]
    for k in starts:
        U,pts=pairs(k,D,T,t,obs)
        masks=[roof(x,k+i)for i,x in enumerate(pts)]
        allw=[]
        for i,j,x,H,car in [(k,k+1,pts[0],U,masks[0]),(k+1,k,pts[1],U.T,masks[1])]:
            excess,_,_=residual(x,H,K,cam[j].inv().apply(p[i]-p[j]),FB[n])
            w=.6**2/(.6**2+excess)
            allw.append(w)
            for h,weight,inside in zip(x,w,car):
                tracks.append(dict(step=k,source=i,region=int(inside),x=h[2],y=h[3],u=h[4],v=h[5],weight=weight))
        mask=np.concatenate(masks);weights=np.concatenate(allw)
        stats.append(dict(k=k,t=t[k],n=len(mask),car=mask.sum(),med_in=np.median(weights[mask]),med_out=np.median(weights[~mask])))
        variants=dict(original=R.from_rotvec(v['base'][k]),softpoint=R.from_rotvec(v['softpoint'][k]))
        for rep in range(-1,reps):
            use=masks if rep<0 else [rs.permutation(m) for m in masks]
            est=oriented(U,[x[~m] for x,m in zip(pts,use)],K,C,FB[n])
            variants['remove' if rep<0 else str(rep)]=est
        a.append(variants)
    rows=[]
    for tag in a[0]:
        seq=[r[tag] for r in a]
        count=sum(q is not None for q in seq)
        y=net(seq,G[790:801],up) if count==10 else np.nan
        rows.append(dict(method=tag,valid=count,angle=y))
    save('region_steps.csv',stats);save('region_results.csv',rows);save('region_tracks.csv',tracks)
    print(rows[:3])
    r=[abs(v['angle']) for v in rows[3:] if v['valid']==10]
    print('complete random trials',len(r),np.percentile(r,[5,50,95]) if r else None)
if __name__=='__main__':test()

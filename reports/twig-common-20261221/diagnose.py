from summary import *
from supplement import options
def blocks(n):
    a,g,t,z=load(n);ref=dict(np.load('data/'+n+'-eval.npz'))
    x=a['poses'][::2,1:4];arm=Rotation.from_quat(a['poses'][::2,4:]).apply(ref['lever'])
    gt=ref['gt'];pos=np.column_stack([np.interp(t,gt[:,0],v,left=np.nan,right=np.nan) for v in gt[:,1:4].T])
    L=np.linalg.norm(np.diff(x,axis=0),axis=1)
    y=estimate(a,g,t);score=options(a,g,t,z)['unshrunk'][0]
    # Extract the actual signed acceleration gate without changing the estimator.
    acc=np.zeros(len(L));upd=MotionScale.update
    idx={v:i for i,v in enumerate(t[:-1]+.5*np.diff(t))}
    def collect(self,nodes):
        r=upd(self,nodes)
        acc[idx[nodes[-1].time]]=r
        return r
    with patch.object(MotionScale,'update',collect):p=run(a,t,a['s'],np.ones((len(L),4)))
    validate(p,ref['live'])
    def gate(aim):
        return np.array([ms.supported(0,s,b,.005,True) for s,b in zip(aim,acc)])
    s0=gate(a['s']);s1=gate(score)
    np.savez_compressed('paths/'+n+'-signals.npz',clock=t[1:]-t[0],length=L,signal=y,acc=acc,strict=s0,extended=s1)
    out=[];j=0
    for i,ti in enumerate(t):
        if ti<t[j]+6.-1.e-6:continue
        start=j;j=i
        sl=slice(start,i)
        dx=x[i]-x[start];dr=arm[i]-arm[start]
        dist=np.linalg.norm(pos[i]-pos[start]);D=np.linalg.norm(dx)
        if not np.isfinite(dist) or min(D,dist)<1. or D<.6*L[sl].sum():continue
        discr=dx.dot(dr)**2+D**2*(dist**2-dr.dot(dr))
        if discr<=0:continue
        true=(np.sqrt(discr)-dx.dot(dr))/D**2-1
        def avg(u):return np.average(u[sl],weights=L[sl])
        out.append(dict(route=n,start=t[start]-t[0],end=ti-t[0],meters=dist,needed=true,base=avg(s0),extended=avg(s1),
                        median=avg(y[:,0]),spread=avg(y[:,1]),ungated=avg(score)))
    return out
if __name__=='__main__':
    out=sum([blocks(n) for n in ROUTES],[])
    save('blocks.csv',out)
    for n in ROUTES:
        r=[v for v in out if v['route']==n]
        get=lambda k:np.array([a[k] for a in r])
        x=get('needed');s=get('base');e=get('extended')
        mask=abs(e-s)>.001
        print(n,len(r),mask.sum(),sum((abs(e-x)<abs(s-x))&mask),'mae, pp',np.round([100*np.mean(abs(i-x)) for i in [s,e]],3),flush=True)

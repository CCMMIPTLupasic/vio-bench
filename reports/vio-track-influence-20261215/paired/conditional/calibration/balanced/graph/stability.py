from dynamic import *
def correction(a, mode='adaptive', slow=1.,fast=15.,speed=3., scale=False):
 x=a['raw'];e,up,v,dt=factors(a,x)
 rest=1/(1+(v/speed)**4)
 alpha=np.exp(-dt/(slow*rest+fast*(1-rest)))
 d=np.zeros_like(e)
 for i in range(1,len(x)):
    d[i]=alpha[i]*(d[i-1]+e[i])
 up=np.roll(up,1,axis=0)
 up[0]=0
 tilt=d-(up*d).sum(axis=1)[:,None]*up
 if mode=='full':tilt=d
 if mode=='none':tilt=np.zeros_like(d)
 if mode=='guard':
    tilt*=np.minimum(1.,.05/np.maximum(norm(tilt),1.e-10))[:,None]
 if mode=='split':
    z=np.r_[0,np.diff(np.floor((x[:,0]-x[0,0])/30))]
    for j in np.flatnonzero(z>0):
        k=min(len(d),np.searchsorted(x[:,0],x[j,0]+30))
        tilt[j:k]-=np.cumprod(alpha[j:k,None],axis=0)*np.array([tilt[j-1]])
 if scale:
    h=a['profile'];g=h[:,2];c=h[:,3];t=x[2::2,0]
    past=np.ones(len(g))
    for j in np.flatnonzero(c<10):
        start=t.searchsorted(t[j]-1.)
        hist=g[start:j][c[start:j]>=10]
        if len(hist):past[j]=np.median(hist)
    x=revise(x,np.r_[past,1.])
 return apply(x,tilt),norm(tilt).max()
def analyze_all(n):
 a=inputs(n)
 for tag,kw in [('base',dict(mode='none')),('tilt',{}),('guard',dict(mode='guard')),('short',dict(fast=1)),('long',dict(slow=15)),('all_axes',dict(mode='full')),('scale',dict(scale=True)),('split',dict(mode='split')),('tau10',dict(fast=10)),('tau20',dict(fast=20)),('speed2',dict(speed=2)),('speed4',dict(speed=4))]:
    y,z=correction(a,**kw);q=evaluate_run(a,y)
    up,vert,horiz=decompose(a,publish(a,y)[0])
    yield dict(ds=n,variant=tag,**q,vertical=vert,horizontal=horiz,peak_deg=np.degrees(z))
if __name__=='__main__':
 rows=[]
 for n in DS:
    obs=list(analyze_all(n));rows.extend(obs)
    print(n,*[round(r['ape'],4) for r in obs],'max',round(obs[1]['peak_deg'],3),flush=True)
 with (root/'stability.csv').open('w') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)

from controls import *
from anchor_scale import AnchorScale
from reference import pairs,align,rms
import sys
A=Path(os.environ.get('ANC','anchor'))
ns=GT+TEST
class Trial(AnchorScale):
    def __init__(self,fb,mode):
        super().__init__(fb)
        self.mode=mode
    def common(self,K):
        x=320./K[0,0]
        if self.mode=='base':return 0.
        if self.mode=='old':return super().common(K)
        side=x if self.mode.startswith('right') or self.theta[1]<=0. else -x
        h=np.array([1.,side]);d=h@self.theta
        sigma=np.sqrt(h@self.cov@h)
        if self.mode.endswith('_ci'):return np.sign(d)*max(0.,abs(d)-1.96*sigma)
        if self.mode.endswith('_test'):return d if abs(d)>1.96*sigma else 0.
        return d
def inputs(n):
    a,init,st,w,acc,corr,_=load(n) if n in GT else cached(n)
    return a,init,st,w,acc,corr
def trial(data,mode,fraction=0.,inject=0.,limit=None,write=None):
    a,init,st,w,acc,corr=data
    k=int((len(init)//2)*fraction)
    cut=np.r_[0,a['cut']]
    init=init[2*k:][:limit]
    count=len(init)//2
    subset=a['rows'][cut[k]:cut[k+count]].astype(float)
    if inject:subset[:,6]+=inject/a['fb']
    blocks=np.split(subset,cut[k+1:k+count]-cut[k])
    stream=streaming.PoseStream(a['T'],a['K'],st,w,acc,tuning=TUNING)
    cal=Trial(a['fb'],mode)
    path=[];history=[]
    def measure(i,j,K,g,v):
        c=corr[i+2*k]
        return c.copy() if np.isfinite(c).all() else None
    with patch.object(motion_bias,'image_correction',measure):
        for i,z in enumerate(init):
            if i==1:
                raw=stream.joint
                class Proxy:
                    def step(self,p,g,v):
                        before=[*cal.theta,cal.cov[0,0],cal.cov[0,1],cal.cov[1,1],cal.common(raw.K)]
                        out,info=raw.step(p,g,v) if mode=='base' else cal.step(raw,p,g,v)
                        history.append([p[0,0],*before,*info,float(raw.covariance is not None),np.linalg.norm(np.diff(p[:,1:4],axis=0),axis=1).sum(),raw.offset/raw.distance])
                        return out,info
                    def __getattr__(self,key):return getattr(raw,key)
                stream.joint=Proxy()
            path.extend(stream.push(z,z,i,lambda:blocks[(i-2)//2]))
    path=np.array(path);h=np.array(history)
    np.testing.assert_array_equal(path[:,0],init[:,0])
    assert np.isfinite(path).all()
    if write:np.savez_compressed(write,path=path,h=h)
    return path,h
def filename(n,mode,frac,inj):
    return f'runs/{n}-{mode}-{round(frac*100)}-{round(inj*100)}'
def evaluate(n,mode,frac,inj,data):
    f=filename(n,mode,frac,inj)
    if Path(f+'.csv').exists():return
    p,h=trial(data,mode,frac,inj,write=f)
    r=dict(live=p,gt=data[0]['gt'],lever=np.zeros(3))
    m=score(r,p);cnt,v=independent(r,p)
    assert abs(m['ape']-v)<1.e-6 and m['paired']==cnt
    if mode in ('base','old','lower') and inj==0. and frac in (0.,.5):
        if frac==0.:
            lab={'base':'base','old':PROPOSED,'lower':'px_full_interval_lower_affine'}[mode]
            check=next(float(row['ape']) for row in read(str(A/'metrics'))if row['route']==n and row['model']==lab)
        else:check=float(next(row for row in read(str(A/'restart'))if row['route']==n)['shared' if mode=='old'else mode])
        assert abs(v-check)<1.e-6,(n,v,check)
    j,i=pairs(p[:,0],r['gt']);g=r['gt'][i,1:4]
    x=align(p[j,1:4],g)-g.mean(0);y=g-g.mean(0)
    scale=(x*y).sum()/(x*x).sum()
    assert abs(v-rms(x-y))<1e-6
    row=dict(route=n,model=mode,frac=frac,inject=inj,scale=scale,shape=rms(x*scale-y),accepted=h[:,13].sum(),packets=len(h),applied=np.mean(h[:,6]!=0),med=np.median(h[:,6]),**m)
    save(f,[row]);print(n,mode,frac,inj,round(v,5),flush=True)
def job(args):
    n,modes,fracs,injs=args
    data=inputs(n)
    for frac in fracs:
        for mode in modes:
            for inj in injs:evaluate(n,mode,frac,inj,data)
def batch(names,modes,fracs=(0.,.5),shifts=(0.,)):
    with ProcessPoolExecutor(2)as pool:list(pool.map(job,[(n,modes,fracs,shifts)for n in names]))
if __name__=='__main__':
    batch(ns[::-1],sys.argv[1:] or ['base','old','lower','lower_ci','lower_test'])

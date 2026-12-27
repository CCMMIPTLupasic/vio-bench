"""First-order response to a coherent group of mistaken tracks."""
from extended import *
from memory import keep
from collections import deque
import inspect
import stereo_observer as so
def group_gain(A,K,score):
    # Bound over arbitrary unions of 4x4 blocks, coherent 2D translation.
    xy=np.clip(np.floor(2*A/K[:2,2]).astype(int),0,3)
    idx=xy[:,0]+4*xy[:,1]
    z=np.stack([np.bincount(idx,weights=s,minlength=16) for s in score.T],axis=1)
    theta=np.arange(8)*np.pi/8.
    dots=z@np.array([np.cos(theta),np.sin(theta)])
    return .5*np.max(np.abs(dots).sum(0)+np.abs(dots.sum(0)))/np.cos(np.pi/16)
def extension():
    code=inspect.getsource(so.fit)
    old='    return np.array([p[-1],info,sensitivity,med,np.linalg.norm(p[3:6]),np.median(np.sqrt(dist)),len(d)])'
    assert code.count(old)==1
    code=code.replace(old,'''    residual_direction=wJ[:,:,6]-np.einsum("ijk,k->ij",wJ[:,:,:6],v)
    standardized=(x[:,2]+(d+p[6])*p[2])
    score=residual_direction*(standardized*w/info)[:,None]
    gain=group_gain(A[good],K,score)
    return np.array([p[-1],info,sensitivity,med,np.linalg.norm(p[3:6]),np.median(np.sqrt(dist)),len(d),gain])''')
    env=dict(np=np,group_gain=group_gain)
    exec(code,env);return env['fit']
response=extension()
def extra(n,D,obs):
    t=D['t'][2::2];K=D['K'];fb=cams[n][0]
    out={k:np.full((len(obs),4,8),np.nan) for k in ['all','pixel6']}
    for i,rows in enumerate(obs):
        for j,(v,r) in enumerate(pairs(rows,D['t'][2*i:2*i+3],D['stamps'],D['rates'],D['T'],K)):
            for key,px in [('all',0.),('pixel6',6.)]:
                y=response(v[:,2:4],v[:,4:6],v[:,6]*fb,K,r,parallax=px)
                if y is not None:out[key][i,j]=y
    out['t']=t
    return out
def trace(t,f,retain=1.):
    vals=[];clock=0.;last=-np.inf;history=deque()
    for x,m in zip(t,f):
        valid=np.isfinite(m).all(1)&(m[:,1]>=1.)&(m[:,2]>0.)
        good=valid[::2].any() and valid[1::2].any()
        dt=x-last;last=x
        if dt>=1.:history.clear();dt=0.
        clock+=dt*(1. if good else retain)
        while history and history[0][0]<clock-10.:history.popleft()
        if good:history.append((clock,*np.median(m[valid][:,[0,1,2,-1]],axis=0)))
        if len(history)<4:vals.append([0.,0.,0.,0.]);continue
        _,b,info,h,gain=np.array(history).T
        delta=np.median(b);mad=1.4826*np.median(np.abs(b-delta))
        se=max(mad,1/np.sqrt(np.median(info)))/np.sqrt(len(b))
        vals.append([delta,se,np.clip(np.median(h),0.,.40),np.median(gain)])
    return np.array(vals)
def apply_cue(z,frac,policy):
    delta,se,h,gain=z.T
    dead=gain*frac
    if policy=='floor':std=np.maximum(.30,dead);lo=dead
    elif policy=='optical':std=np.maximum(.30,dead);lo=np.zeros_like(std)
    elif policy=='both':std=np.hypot(.30,dead);lo=dead
    else:raise ValueError(policy)
    return np.column_stack([-np.sign(delta)*np.minimum(.20,np.maximum(0.,np.abs(delta)-np.hypot(2*se,b))*h) for b in (std,lo)])
def pair_cues(t,tr,frac,policy):
    u,v=[apply_cue(z,frac,policy) for z in tr]
    return np.c_[t,np.where(u*v>0,np.sign(u)*np.minimum(abs(u),abs(v)),0.)]
def inspect_clean(n):
    dest=folder/(n+'-spatial.npz')
    if not dest.exists():
        D,obs=read(n)
        if n not in cams:cams[n]=(float(np.load('frames/'+n+'/imu.npz')['fb']),1.5)
        f=extra(n,D,obs)
        check=np.load(folder/(n+'-fit.npz'))
        for k in ('all','pixel6'):np.testing.assert_allclose(f[k][:,:,:7],check[k],atol=1.e-10,rtol=0.)
        np.savez_compressed(dest,**f)
    f=dict(np.load(dest))
    tr=[trace(f['t'],f[k]) for k in ('all','pixel6')]
    for x in tr:
        z=x[x[:,2]>0.]
        if len(z):print(n,len(z),np.percentile(z[:,3],[10,50,90]).round(3),np.median(abs(z[:,0])).round(3),flush=True)
    if n not in routes:return
    a=load(n);rows=[]
    for frac,policy in [(0.,'floor'),(.5,'floor'),(1.,'floor'),(1.,'optical'),(1.,'both'),(1.5,'floor')]:
        cue=pair_cues(f['t'],tr,frac,policy)
        p,s=capped(a,cue,'soft')
        if not frac:e.validate(p,np.load('paths/'+n+'-extended20.npz')['p'])
        rows.append(dict(**score(n,a,policy,p),frac=frac))
    save('spatial-'+n+'.csv',rows)
    print(n,[round(float(x['ape']),3) for x in rows],flush=True)
if __name__=='__main__':
    for n in sys.argv[1:] or routes+['long','penno']:inspect_clean(n)

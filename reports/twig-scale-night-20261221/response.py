"""Estimate coherent image error from epipolar residuals and block influence."""
from coherent import *
import coherent as co
import inspect
def error_blocks(uv,K,err,u):
    # Component orthogonal to the predicted parallax cannot be accounted for
    # by any source disparity adjustment under the current motion.
    n=np.c_[u[:,1],-u[:,0]]
    n/=np.maximum(1.e-6,np.linalg.norm(n,axis=1))[:,None]
    xy=np.clip(np.floor(2*uv/K[:2,2]).astype(int),0,3)
    idx=xy[:,0]+4*xy[:,1]
    perp=n*np.clip((err*n).sum(1),-2.,2.)[:,None]
    total=np.array([np.bincount(idx,weights=v,minlength=16) for v in perp.T]).T
    return np.c_[total,np.bincount(idx,minlength=16)].ravel()
def rich_fit():
    source=inspect.getsource(co.extension)
    source=source.replace('env=dict(np=np,group_gain=group_gain)','env=dict(np=np,group_gain=group_gain,error_blocks=error_blocks)')
    source=source.replace('    return np.array([p[-1],info,sensitivity,med,np.linalg.norm(p[3:6]),np.median(np.sqrt(dist)),len(d),gain])','''    meta=np.array([p[-1],info,sensitivity,med,np.linalg.norm(p[3:6]),np.median(np.sqrt(dist)),len(d),gain])
    return np.r_[meta,error_blocks(A[good],K,err,u)]''')
    env=globals().copy();exec(source,env);return env['extension']()
measure=rich_fit()
def compute(n,D,obs,params):
    K=D['K'];fb=cams[n][0]
    out=np.full((len(obs),4,56),np.nan)
    for i,rows in enumerate(obs):
        for j,(v,r) in enumerate(pairs(rows,D['t'][2*i:2*i+3],D['stamps'],D['rates'],D['T'],K)):
            y=measure(v[:,2:4],v[:,4:6],v[:,6]*fb,K,r,**params)
            if y is not None:out[i,j]=y
    return out
def infer(t,obs):
    obs=obs.copy()
    # Residual direction in the reverse estimate has the opposite sign.
    cells=obs[:,:,8:].reshape(len(t),4,16,3)
    cells[:,1::2,:,:2]*=-1.
    good=np.isfinite(obs).all(2)&(obs[:,:,1]>=1.)&(obs[:,:,2]>0.)
    packet=good[:,::2].any(1)&good[:,1::2].any(1)
    keep=good&packet[:,None]
    cells[~keep]=0.
    # Average within the same causal 10 s history as the scale votes.
    end=np.cumsum(cells.sum(1),axis=0)
    start=np.searchsorted(t,t-10.,side='left')
    acc=end-np.pad(end,((1,0),(0,0),(0,0)))[start]
    count=acc[:,:,2]
    signal=np.linalg.norm(acc[:,:,:2],axis=2)/np.maximum(count,1.)
    # RMS of the persistent transverse component with weights by sample count.
    rms=np.sqrt((signal**2*count).sum(1)/np.maximum(count.sum(1),1.))
    return np.c_[trace(t,obs[:,:,:8]),rms]
def estimates(n,D,obs):
    t=D['t'][2::2]
    return np.array([infer(t,compute(n,D,obs,dict(parallax=p))) for p in (0.,6.)])
def newcue(t,arrays,mode):
    per=[]
    for arr in arrays:
        z=arr[:,:4].copy()
        if mode.startswith('res'):
            factor=float(mode[3:])
            z[:,3]*=arr[:,4]*factor
        elif mode.startswith('fix'):
            z[:,3]*=float(mode[3:])
        elif mode=='none':z[:,3]=0.
        else:raise ValueError(mode)
        per.append(apply_cue(z,1.,'optical'))
    u,v=per
    return np.c_[t,np.where(u*v>0,np.sign(u)*np.minimum(abs(u),abs(v)),0.)]
rules=('none','fix0.5','fix1.0','res2','res4')
def clean(n):
    D,obs=read(n)
    if n not in cams:cams[n]=(float(np.load('frames/'+n+'/imu.npz')['fb']),1.5)
    path=folder/(n+'-res.npz')
    t=D['t'][2::2]
    if not path.exists():
        z=estimates(n,D,obs)
        np.savez_compressed(path,t=t,z=z)
    else:z=np.load(path)['z']
    r=z[0];print(n,'perp',np.percentile(r[r[:,2]>0.,4],[10,50,90]).round(3),flush=True)
    if n not in routes:return []
    a=load(n);rows=[]
    for mode in rules:
        p,s=capped(a,newcue(t,z,mode),'soft')
        if mode=='none':e.validate(p,np.load('paths/'+n+'-extended20.npz')['p'])
        if mode=='fix1.0':e.validate(p,np.load('paths/'+n+'-rule-optical-1.0.npz')['p'])
        rows.append(score(n,a,mode,p))
        np.savez_compressed('paths/'+n+'-res-'+mode+'.npz',p=p,s=s)
    print(n,[round(float(r['ape']),3) for r in rows],flush=True)
    return rows
if __name__=='__main__':save('response-clean.csv',sum(map(clean,routes+['long','penno']),[]))

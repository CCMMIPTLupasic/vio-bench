"""Diagnostic controls only. GT is never used in inference versions."""
from experiment import *
from bridge import bridge

def diagnose(n):
    a,mask,i,j,ix,gyro,clock,gt=setup(n)
    K=a['K'];f=np.diag(K)[:2];pp=K[:2,2]
    def rays(v):return np.c_[(v-pp)/f,np.ones(len(v))]
    x=(gyro[j].inv()*gyro[i])[ix].apply(rays(a['src'][mask]))
    y=a['target'][mask];rho=a['rho'][mask]
    signed,normal,ok=[v[mask]for v in prior(a)]
    w=curve()[a['age'][mask]]
    lag=1/(1+(signed/2)**2)
    s=a['s'][mask];t=a['t'][mask];g=a['gt'];T=a['T']
    rows=[]
    def evaluate(key,weights,target,start=None):
        target=rays(target)
        q,it,step=solve(i,j,len(clock),ix,x,target,gyro,rho,f,weights,start=start)
        delta=align(q,gt)-gt
        Z=x+gyro[j].inv().apply(q[i]-q[j])[ix]*rho[:,None]
        err=norm((Z[:,:2]-target[:,:2]*Z[:,2:])*f)
        near=np.where(abs(clock[:,None]-clock[None,:]-2.04)<.001)
        rpe=rms(delta[near[0]]-delta[near[1]])
        extent=norm(np.diff(q,axis=0)).sum()/norm(np.diff(gt,axis=0)).sum()
        # SE3 scale held fixed for primary APE. Additional similarity fit for diagnosis.
        cen=gt-gt.mean(0);pos=delta+cen
        k=np.sum(cen*pos)/np.sum(pos*pos)
        rows.append(dict(route=n,method=key,frames=len(clock),ape=rms(delta),rpe=rpe,it=it,step=step,
             objective=np.sum(weights*np.log1p(err**2)),scale=k,sim3=rms(k*pos-cen),length_ratio=extent))
        return q
    init=evaluate('age',w,y)
    evaluate('lag',w*lag,y)
    evaluate('lag_warm',w*lag,y,init)
    yc=y-signed[:,None]*normal
    evaluate('shift',w,yc)
    evaluate('shift_warm',w,yc,init)
    for k in ('slerp','bridge'):
        b=bridge(a,a['time']) if k=='bridge' else Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(a['time'])
        p=np.column_stack([np.interp(a['time'],g[:,0],v)for v in g[:,1:4].T])+b.apply(T[:3,3])
        cam=b*Rotation.from_matrix(T[:3,:3])
        z=(cam[t].inv()*cam[s]).apply(rays(a['src'][mask]))
        motion=cam[t].inv().apply(p[s]-p[t])
        base=z[:,:2]/np.maximum(z[:,2:],.05)*f+pp
        u=(motion[:,:2]*z[:,2:]-motion[:,2:]*z[:,:2])*f
        direction=u[:,::-1]*[1,-1]/np.maximum(norm(u)[:,None],1.e-10)
        keep=(norm(motion)>.02)&(norm(u)>1.e-7)&(z[:,2]>.1)
        bias=np.where(keep,dot(direction,y-base),0)
        perfect=y-bias[:,None]*direction
        evaluate('oracle_'+k,w,perfect,init)
        evaluate('oracle_'+k+'_same',w,np.where(ok[:,None],perfect,y),init)
    print(n,[(r['method'],round(r['ape'],4))for r in rows],flush=True)
    return rows
if __name__=='__main__':
    rows=[]
    for n in names:
        rows+=diagnose(n);save('diagnosis',rows)

from signals import *
from clock_paths import posterior
def simulate(n):
    a=data(n);s=a['stamps'];w=a['rates'];t=a['t']
    y=np.load(f'optical/{n}.npz')['pnp'][:,:3]
    ss=(s-t[0])/(t[-1]-t[0]);tt=(t[:-1]-t[0])/(t[-1]-t[0])
    rows=[];saved={}
    for mode in ('clean','offset','ramp','jump','pulse'):
        for sign in ([1] if mode=='clean'else [1,-1]):
            def delta(x):
                if mode=='clean':return np.zeros_like(x)
                if mode=='offset':return np.full_like(x,4*sign)
                if mode=='ramp':return 4*sign*np.clip(x,0.,1.)
                if mode=='jump':return 4*sign*np.clip((x-.5)*np.ptp(t)/.2,0.,1.)
                return 4*sign*np.sin(2*np.pi*x)
            s2=s+delta(ss)/1000.
            assert np.all(np.diff(s2)>0)
            q,l=posterior(t,s2,w,y)
            if mode=='clean':
                ref=q.copy()
                np.testing.assert_allclose(q[:,0],np.load('clocks/'+n+'.npz')['pnp'][:,0]*1.e3,atol=1.e-6)
            saved[mode+str(sign)]=np.c_[q,delta(tt)]
            mask=(t[:-1]-t[0]>10.)&(tt>=(.5 if mode=='jump'else 0))
            for j,tag in enumerate(['constant','walk','mixture']):
                error=q[mask,j]-ref[mask,j]-delta(tt)[mask]
                rows.append(dict(route=n,scenario=mode,sign=sign,model=tag,estimated=q[-1,j],weight_constant=q[-1,3],weight_fast=q[-1,-1],
                                 reference=ref[-1,j],rmse=np.mean(error**2)**.5,mae=abs(error).mean(),final=error[-1],advantage=(l[2]-l[0])/len(t)))
    print(n,flush=True)
    np.savez_compressed('clock_trials/'+n+'.npz',**saved)
    save('clock_trials/'+n+'.csv',rows)
    return rows
if __name__=='__main__':
    Path('clock_trials').mkdir(exist_ok=True)
    save('clock_trials.csv',sum(map(simulate,ALL+SPOT+list(CAL)),[]))

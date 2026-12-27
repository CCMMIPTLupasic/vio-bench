"""Keep MotionScale measurement identical, replace the decay of past information only."""
from shape import *
from physics import legacy
from unittest.mock import patch
from tools.native_joint import motion_scale as ms
import inspect
def timed(c,fac,tau):
    t=c['poses'][::2,0]
    v=np.diff(c['poses'][::2,1:4],axis=0)/np.diff(t)[:,None]*fac
    if tau:
        src=inspect.getsource(MotionScale)
        old='dt / 45.0 * min(1.0, weight / 10.0)'
        assert src.count(old)==1
        ns=dict(vars(ms))
        exec(src.replace(old,'dt / '+str(float(tau))),ns)
        with patch.object(MotionScale,'update',ns['MotionScale'].update):
            return legacy(t[:-1]+.5*np.diff(t),v,c['f'])
    return legacy(t[:-1]+.5*np.diff(t),v,c['f'])
if __name__=='__main__':
    out=[];rev=[]
    for n in cams:
        c=dict(np.load(ROOT/f'cache/{n}.npz'));a=load(n);N=len(c['s']);j=N//2
        t=c['poses'][::2,0];t=t[1:]-t[0];curves={'t':t-t[j-1]}
        for tau in (0,15,45):
            b=timed(c,1.,tau)
            if tau:
                p,_=replay(n,a,policy(dict(same=b),'same'))
                r=e.score(a,p); m,u=independent(a,p)
                assert r['paired']==m and abs(r['ape']-u)<1.e-6
                out.append(dict(route=n,model='tau'+str(tau),**r))
                print(n,tau,r['ape'],flush=True)
            else:np.testing.assert_allclose(b,c['b'],atol=1.e-10)
            for fac in (.9,1.1):
                change=np.full((N,1),fac);change[:j]=2.-fac
                x=timed(c,change,tau)
                curves[f'b{tau}_{fac}']=x
                k=np.flatnonzero(np.convolve((x[j:]*np.sign(1-fac)>0).astype(int),np.ones(3),mode='valid')>=3)
                rev.append(dict(route=n,fac_after=fac,tau=tau,seconds=t[j+k[0]+2]-t[j-1] if len(k) else ''))
        np.savez('cache/'+n+'-curves.npz',**curves)
        save('memory-ape.csv',out);save('memory-reversal.csv',rev)

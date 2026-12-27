"""Instrument the velocity comparison. A positive scale error here means a longer observed step."""
from playback import *
from physics import gates,policy,legacy
import csv
def shape(t,v,f,seconds=6.):
    # First two low-frequency modes with offset and drift projected out.
    # Measure both the cosine of the angle and the ratio of norms in R^6.
    H=0.;Y=0.;prev=0;z=np.zeros((len(t),4))
    for i,ti in enumerate(t):
        if not np.isfinite(f[i]).all():
            H=Y=0.;prev=i+1;continue
        j=max(prev,t.searchsorted(ti-seconds-1e-6)); sl=slice(j,i+1)
        if i-j<5 or ti-t[j]<.8*seconds:continue
        x=(t[sl]-ti)/(ti-t[j])+.5
        Q=np.linalg.qr(np.stack([x**l for l in range(4)],1))[0][:,2:].T
        V=Q@v[sl];F=Q@(f[sl]-f[j])
        A=np.linalg.norm(V);B=np.linalg.norm(F)
        rho=np.clip(np.sum(V*F)/max(A*B,1.e-14),-1.,1.)
        delta=np.log(max(B,1.e-12)/max(A,1.e-12))
        # One effective observation per analysis horizon. Suppress weak motion
        # and disagreement of shapes. 0.06 m/s is inherited from MotionScale.
        var=(.06**2*2*np.sum(np.mean(abs(Q),axis=1)**2)*len(x)**2/4. + (A*B)*max(0.,2*(1-rho)))/max(A*B,1.e-14)
        w=max(0.,rho)**2/var*(ti-t[i-1])/seconds
        decay=np.exp(-(ti-t[i-1])/45.)
        H=decay*H+w;Y=decay*Y+delta*w
        z[i]=[rho,delta,Y/(400.+H),Y/max(H,1.e-14)]
    return z

def signals(c,fac):
    edges=c['poses'][::2,0]; t=edges[:-1]+np.diff(edges)*.5
    v=fac*np.diff(c['poses'][::2,1:4],axis=0)/np.diff(edges)[:,None];f=c['f']
    y=shape(t,v,f)
    b=legacy(t,v,f)
    return dict(b=b,rho=y[:,0],ratio=y[:,1],avg=y[:,3],shrunk=y[:,2])
def check(n,blocks):
    c=dict(np.load(ROOT/f'cache/{n}.npz')); t=c['poses'][::2,0];t=t[1:]-t[0]
    out=[]
    for fac in (1.,.9,1.1):
        d=signals(c,fac)
        for r in blocks:
            if r['route']!=n:continue
            i=np.argmin(abs(t-float(r['end'])));assert abs(t[i]-float(r['end']))<1e-5
            out.append(dict(route=n,end=t[i],fac=fac,goal=(1+float(r['needed']))/fac-1,**{k:x[i] for k,x in d.items()}))
    return out
def bench_shape(n):
    a=load(n); c=dict(np.load(ROOT/f'cache/{n}.npz')); d=signals(c,1.)
    out=[]
    for mode in ('shape_only','shape_prior','shape_sign','shape_plus'):
        def rule(i,s):
            rho=max(0.,d['rho'][i])
            if mode=='shape_only':return s*rho*rho
            b=d['shrunk' if mode!='shape_plus' else 'b'][i]
            if b*s<=0.:return 0.
            if mode=='shape_sign':return s
            return s*b**4/(b**4+.005**4)*(rho*rho if mode=='shape_plus' else 1.)
        p,_=replay(n,a,rule);r=e.score(a,p); m,u=independent(a,p)
        assert r['paired']==m and abs(r['ape']-u)<1.e-6
        out.append(dict(route=n,model=mode,**r));print(n,mode,round(r['ape'],5),flush=True)
    return out
if __name__=='__main__':
    rows=list(csv.DictReader(open('blocks.csv')))
    out=sum([check(n,rows) for n in cams],[]);save('stress.csv',out)
    result=[]
    for n in cams:
        result.extend(bench_shape(n));save('shape-ape.csv',result)

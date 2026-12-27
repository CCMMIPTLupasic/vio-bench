"""Linearised response of the two-mode log ratio to specific-force noise."""
from playback import *
from physics import fit
import csv
def response(edges,f):
    t=edges[:-1]+.5*np.diff(edges)
    x=(t-t[-1])/(t[-1]-t[0])+.5
    Q=np.linalg.qr(np.stack([x**l for l in range(4)],1))[0][:,2:].T
    # derivative of log ||Q F|| with respect to the packet velocity
    F=Q@(f-f[0])
    return (Q.T@F)/np.sum(F*F)

def sensitivity(edges,f,density):
    t=edges-edges[0];dt=np.diff(t)
    h=response(t,f)
    l=h[::-1].cumsum(0)[::-1];r=l-h
    variance=density**2*np.sum(dt[:,None]*(l*l+l*r+r*r))/3.
    # A *change* in tilt produces time-varying residual gravity.
    # Unknown horizontal direction, maximum projection given a fixed magnitude.
    mean_t=.5*(t[1:]+t[:-1])
    mean_t2=(t[1:]**2+t[1:]*t[:-1]+t[:-1]**2)/3.
    constant=mean_t@h
    assert np.linalg.norm(constant)<1.e-7
    g=f[-1]-f[0];g=g/np.linalg.norm(g)
    a=9.81*np.deg2rad(.1)*(.5*mean_t2@h)/t[-1]
    return np.sqrt(variance),np.linalg.norm(a-g*(g@a))
def synthetic():
    # 25 velocity packets, 96 samples each. Check the continuous white model
    # against discrete ZOH integration and finite differences.
    t=np.arange(26)*.24
    x=t[:-1]+.12
    v=np.stack((np.sin(x*1.1),np.cos(x*1.5),0*x),1)
    f=v*1.12+np.array([.5,2.,4.])+x[:,None]*np.array([0.,.04,9.81])
    k,_=fit(x,v,f,np.diff(t),.01);assert abs(k-.12)<1e-10
    assert np.isinf(fit(x,0*v+1,f,np.diff(t),.01)[1])
    h=response(t,f); sd,_=sensitivity(t,f,.01)
    rng=np.random.default_rng(42);u=[]
    for j in range(40):
        noise=rng.normal(size=(100,25,96,3))*.01*np.sqrt(.0025)
        vel=noise.reshape(100,-1,3).cumsum(axis=1).reshape(noise.shape)-noise*.5
        u.extend(np.einsum('ij,nij->n',h,vel.mean(axis=2)))
    print('white sigma predicted / 4000 simulations',sd,np.std(u))
    assert abs(np.std(u)/sd-1)<.05
if __name__=='__main__':
    synthetic()
    blocks=list(csv.DictReader(open('blocks.csv')));results=[]
    for n in cams:
        c=dict(np.load(ROOT/f'cache/{n}.npz'))
        t=c['poses'][::2,0];t=t-t[0];a=[]
        for row in blocks:
            if row['route']!=n:continue
            i=np.argmin(abs(t-float(row['start'])));j=np.argmin(abs(t-float(row['end'])))
            sd,tilt=sensitivity(t[i:j+1],c['f'][i:j],float(row['density']))
            a.append([sd,tilt]);results.append(dict(route=n,start=t[i],end=t[j],white_pp=100*sd,tilt_pp=100*tilt))
        print(n,np.round(100*np.median(a,axis=0),3))
    save('sensitivity.csv',results)

"""Coherence tests across adjacent windows. A revision only moves the current and future anchors."""
from rolling import *
from perturb import run
from summarize import *
import sys
def clipped(o):
    r=o['r'].copy();r[:,15]=np.clip(r[:,15],.006,.024)
    return dict(o,r=r)
def aggregate(y,h,lag=2,variant='mean',floor=.01,limit=.1,turn=1.):
    # At time j obtain a fresh estimate for the j-lag packet using 1+lag views.
    # Record only the incremental displacement relative to its previous estimate.
    n=len(h);lag=min(n-1,lag);est=h[:,:lag+1,3].copy()
    total=np.zeros(n);sq=np.zeros(n)
    for k in range(lag+1):
        a=h[k:,k,3];N=n-k;total[:N]+=a;sq[:N]+=a*a
        m=total[:N]/(k+1);var=np.maximum(0.,sq[:N]/(k+1)-m*m)
        if variant=='mean':u=m
        elif variant=='shrink':u=m*(m*m+floor**2)/(m*m+var+floor**2)
        elif variant=='ratio':u=m/np.sqrt(1.+var/floor**2)
        elif variant=='min':
            u=a if not k else np.where(a*est[k-1:-1,k-1]>0,np.sign(a)*np.minimum(abs(a),abs(est[k-1:-1,k-1])),0.)
        else:raise KeyError(variant)
        est[k:,k]=u
    g=h[:,:lag+1].copy();g[:,:,3]=est
    return revise(y,g,lag=lag,cap=limit,turn=turn)
def taper(o,h,abs_m=.015,relative=.02,method='tanh'):
    r=o['r'];d=norm(r[:,1:4])*r[:,0]
    maxs=np.clip(relative+abs_m/np.maximum(d,.001),.005,.1)
    g=h.copy()
    for k in range(min(len(h),h.shape[1])):
        x=h[k:,k,3]
        lim=maxs[:len(x)]
        if method=='tanh':g[k:,k,3]=lim*np.tanh(x/lim)
        elif method=='cauchy':g[k:,k,3]=x/(1.+(x/lim)**2)
    return g
def profiles(a):
    rows=[]
    def add(tag,z):
        rr=evaluate(a,z,tag)
        rows.append(rr)
    y=combined(a,metric=None);o=observations(a,y)
    add('current',a['y']);add('tilt',y)
    for name,c,obs in [('sq',Options(unc=2.),o),('bound',Options(unc=2.),clipped(o)),('lin',Options(),o),
                         ('med',Options(unc=1.5),clipped(o)),('long',Options(unc=2.,span=5.),clipped(o))]:
        h,bias=history(a,obs,c,nlag=6)
        for k in [0,1,2,4,6]:
            add(f'{name}-{k}',revise(y,h,lag=k))
        for mode in ('mean','min','shrink','ratio'):
            for lag in (1,4):
                add(f'{name}-{mode}-{lag}',aggregate(y,h,lag,mode))
        for mode in ('tanh','cauchy'):
            g=taper(obs,h,method=mode)
            add(f'{name}-{mode}',revise(y,g,lag=0))
            add(f'{name}-{mode}-avg',aggregate(y,g,4,'mean'))
        add(name+'-turn',aggregate(y,h,4,'mean',turn=.5))
        add(name+'-decay',revise(y,h,lag=4,ratio=.6,fraction=.6))
    return rows
if __name__=='__main__':
    if len(sys.argv)==1:
        rows=[]
        for v in ['main','wide','recentB','recentA','wideB']:
            for n in routes:
                rows.extend(profiles(load(n,v)))
                write('robust.csv',rows)
                print(v,n,flush=True)
    else:
        folder='coherence'
        run(int(sys.argv[1]),['patch','drop','drift','noise','acc','vibration'],['main','wide'],folder,profiles)
        stats=summarize(folder);show(stats,'sq-0')

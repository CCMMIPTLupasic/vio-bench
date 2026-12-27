"""Empirical angular-rate response. All inputs in radians and seconds."""
from pathlib import Path
import numpy as np
import csv
from angular import segments
from score import load, routes, root
folder=Path(__file__).resolve().parent
models=['constant','prop','linear','quad','signed']
cols={'constant':[0], 'prop':[1], 'linear':[0,1], 'quad':[0,1,2], 'signed':[0,1,2]}
def solve(x,y,kind,prior=.03):
    """Six robust iterations with the Turn ridge, adding slope variation at 1 rad/s."""
    ix=cols[kind]
    X=np.column_stack([np.ones(len(x)),x,x*rate(x,kind)])[:,ix]
    z=np.zeros(len(ix))
    if ix[0]==0:z[0]=np.median(y)
    for _ in range(6):
        r=y-np.einsum('ij,j->i',X,z)
        s=max(.001,1.4826*np.median(np.abs(r)))
        w=1/np.sqrt(1+(r/(1.5*s))**2)
        H=np.einsum('ni,n,nj->ij',X,w,X)+np.diag(np.array([0,(s/.03)**2,(s/prior)**2])[ix])
        z=np.linalg.solve(H,np.einsum('ni,n,n->i',X,w,y))
    out=np.zeros(3)
    out[ix]=z
    return out

def rate(x,kind):
    return np.abs(x) if kind=="signed" else x

def predict(p,x,kind):
    return p[0]+x*(p[1]+rate(x,kind)*p[2])

def graph(a):
    rows=list(segments(a))
    clock=a['native'][:,0]
    t=clock-clock[0]
    i=clock.searchsorted(a['stamps'][0])
    starts={}
    for j in range(i+1,len(t)):
        if t[j]-t[i]>=.5:
            starts[j]=i
            i=j
    return np.array([[t[starts[j]],end,g[1],v[1]-g[1]] for j,end,g,v in rows])

def pnp(a,n):
    t=a['native'][:,0]-a['native'][0,0]
    with open(folder.parent/('klt-'+n+'.csv')) as f:
        rows=[(float(r['t']),float(r['gy']),float(r['vy'])) for r in csv.DictReader(f) if r['area']=='all' and r['direction']=='forward']
    out=[]
    for end,g,v in rows:
        k=np.argmin(abs(t-end))
        assert k>=2 and abs(t[k]-end)<1.e-6
        out.append([t[k-2],end,g,v-g])
    return np.array(out)

def write(name,rows):
    with open(folder/name,'w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)

def read(name):
    with open(folder/name) as f:return list(csv.DictReader(f))

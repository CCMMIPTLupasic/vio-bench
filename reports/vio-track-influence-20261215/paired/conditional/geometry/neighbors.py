"""Descriptive test for spatial clustering of epipolar outliers in a frozen M3ED excerpt."""
import numpy as np
from pathlib import Path
import csv
from scipy.spatial.distance import cdist

d=Path(__file__).absolute().parent
def create():
    import sys
    sys.path.insert(0,str(d.parent.parent/'usage'))
    import forecast
    code=Path(forecast.__file__).read_text()
    start=code.index('def collect():')
    stop=code.index('def evaluate(x',start)
    namespace=vars(forecast).copy()
    f=code[start:stop].replace('pid=pid,','pid=pid,x=x[-1,i,0],y=x[-1,i,1],xs=q[i,1],ys=q[i,2],')
    exec(f,namespace)
    raw=namespace['collect']()
    old=np.genfromtxt(d.parent.parent/'usage/fresh.csv',delimiter=',',names=True)
    data={key:np.array([row[key] for row in raw]) for key in ['pid','x','y','xs','ys','error','risk','t','s','target_s']}
    for k in ['pid','t','s','error','risk']:np.testing.assert_allclose(data[k],old[k],atol=1.e-8)
    np.savez_compressed(d/'spatial.npz',**data)

def run():
    data=np.load(d/'spatial.npz')
    q=1.-data['risk']
    groups=np.digitize(q,[.5,.75,.85,.9,.95,.99])
    _,ids=np.unique(np.stack([data['s'],data['t']],axis=1),axis=0,return_inverse=True)
    rows=[]
    for pos in ('source','target'):
        coords=np.stack([data[k] for k in (('x','y') if pos=='target' else ('xs','ys'))],1)
        for limit in [2,5]:
            bad=(data['error']>limit)
            for radius in [20,40,80]:
                events=[]
                for u in np.unique(ids):
                    idx=np.flatnonzero(ids==u)
                    if len(idx)<3:continue
                    dist=cdist(coords[idx],coords[idx])
                    for j in np.flatnonzero(bad[idx]):
                        # Compare the closest neighbor with other points in the same q bin.
                        dist[j,j]=np.inf
                        k=np.argmin(dist[j])
                        if dist[j,k]>radius:continue
                        control=(dist[j]>radius)&np.isfinite(dist[j])&(groups[idx]==groups[idx[k]])
                        if not np.any(control):continue
                        events.append((data['target_s'][idx[j]],float(bad[idx[k]]),bad[idx[control]].mean()))
                if not events:continue
                t,near,control=np.array(events).T
                # Block by target time, with possible reuse of points across adjacent frames.
                b=((t-t.min())/2).astype(int)
                n=np.bincount(b)
                rng=np.random.default_rng(42)
                draw=rng.integers(len(n),size=(4000,len(n)))
                dif=np.bincount(b,weights=near-control)
                lo,hi=np.nanpercentile(dif[draw].sum(1)/n[draw].sum(1),[2.5,97.5])
                row=dict(position=pos,threshold_px=limit,radius_px=radius,n=len(t),p_near=near.mean(),p_control=control.mean(),diff=near.mean()-control.mean(),low=lo,high=hi,blocks=len(n))
                rows.append(row)
                print(pos,limit,radius,len(t),np.round([near.mean(),control.mean(),lo,hi],4))
    with open(d/'spatial.csv','w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
if __name__=='__main__':
    if not (d/'spatial.npz').exists():create()
    run()

import csv
import numpy as np
from scipy.spatial.transform import Rotation
from ape_metric import pairs,norm
from experiment import save
from signals import ROUTES

def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))

def displacement(n,m):
    with np.load('data/'+n+'.npz') as a:
        gt=a['gt']
        lever=a['lever'] if 'lever' in a else np.zeros(3)
    p=np.load('ct/'+n+'-'+m+'.npz')['path']
    j,i=pairs(p[:,0],gt)
    t=p[j,0]
    k=t.searchsorted(t+2)
    s=np.flatnonzero(k<len(t))
    s=s[t[k[s]]-t[s]<2.3]
    x=p[j,1:4]+Rotation.from_quat(p[j,4:]).apply(lever)
    y=gt[i,1:4]
    d=norm(y[k[s]]-y[s])
    s=s[d>.5]
    d=d[d>.5]
    est=norm(x[k[s]]-x[s])
    def angle(q):
        R=Rotation.from_quat(q)
        return (R[s].inv()*R[k[s]]).magnitude()*180/np.pi
    da=angle(gt[i,4:])-angle(p[j,4:]) if np.ptp(gt[:,4:]) and np.any(np.ptp(gt[:,4:],axis=0)>1.e-5) else None
    return dict(intervals=len(d),distance_rmse_m=np.sqrt(np.mean((d-est)**2)),distance_med_pct=100*np.median(abs(est/d-1)),
                turn_rmse_deg=np.sqrt(np.mean(da**2)) if da is not None else '')
def main():
    rows=read('results')+read('adaptive')+read('expanded')
    assert len(rows)==len(ROUTES)*11
    summary=[];seg=[]
    for n in ROUTES:
        r={x['model']:x for x in rows if x['route']==n}
        assert len(r)==11
        for expanded in (False,True):
            subset=[x for m,x in r.items() if m.endswith('_all')==expanded]
            assert len({x['checksum']for x in subset})==1
            assert all(x['used']==x['available' if expanded else 'selected'] for x in subset)
        assert all(len({x[k]for x in r.values()})==1 for k in ('paired','poses','packets','available','selected'))
        summary.append(dict(route=n,mean_base=float(r['base']['mean']),mean_all=float(r['base_all']['mean']),**{m:float(v['ape']) for m,v in r.items()}))
        for m,v in r.items():
            a=displacement(n,m)
            assert a['intervals']==int(v['n2'])
            seg.append(dict(route=n,model=m,ape_m=v['ape'],**a))
    save('summary',summary);save('segments',seg)
    for m in ['empirical','empirical_all']:
        baseline=next(x for x in rows if x['route']=='m3ed' and x['model']==m)
        control=[x for x in read('control') if x['model']==m]
        assert len({x['seed'] for x in control})==20 and all(x['checksum']==baseline['checksum']for x in control)
        errs=np.array([float(x['ape'])for x in control])
        print(m,baseline['ape'],np.percentile(errs,[0,50,100]),(errs<float(baseline['ape'])).sum())
if __name__=='__main__':main()

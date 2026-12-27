"""Common subsets for all variants of an individual camera experiment."""
from camera_trials import *
import csv
def resummarize(n):
    D,obs=read(n)
    out=[]
    for f in sorted(dest.glob(n+'-*.npz')):
        kind=f.stem[len(n)+1:]
        z=dict(np.load(f))
        keys=['base','old','dual','paired']
        stats=list(intervals(n,D,z['length'],z['ref'],{k:z[k] for k in keys}))
        save(str(f.with_suffix('.csv')),stats)
        g=np.array([r['gt_m'] for r in stats if r['accepted']]);m=np.isfinite(z['length'])&np.isfinite(z['ref'])
        for key in keys:
            est=np.array([r[key] for r in stats if r['accepted']])
            err=est-g
            out.append(dict(route=n,kind=kind,tag=key,total=len(stats),valid=len(g),frame_percent=100*m.sum()/m.size,MAE=np.mean(abs(err)) if len(g) else np.nan,RMSE=np.mean(err**2)**.5 if len(g) else np.nan,weighted_pct=100*abs(err).sum()/g.sum() if len(g) else np.nan,signed_pct=100*err.sum()/g.sum() if len(g) else np.nan,gt_m=g.sum(),active_pct=100*np.mean(z[key]!=0)))
    return out
if __name__=='__main__':
    data=sum([resummarize(n) for n in ('sand','long','ponds','penno','city') if (folder/(n+'-obs.npz')).exists()],[])
    save('camera-summary.csv',data)
    for r in data:
        if r['kind']=='clean':print(r['route'],r['tag'],r['valid'],round(r['MAE'],2),round(r['weighted_pct'],2))

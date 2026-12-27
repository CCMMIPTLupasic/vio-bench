from reproduce import *
from transport import velocity,norm,rms
from signals import save
from scipy.spatial.transform import Rotation as R,Slerp
def one(n):
    a=observations(n);t=a['t'];gt=a['gt']
    Q=Slerp(gt[:,0],R.from_quat(gt[:,4:]))(t.clip(gt[0,0],gt[-1,0]))
    p=np.stack([np.interp(t,gt[:,0],c) for c in gt[:,1:4].T],axis=1)
    true_step=Q[:-1].inv().apply(np.diff(p,axis=0))
    keep=(t[:-1]>=gt[0,0])&(t[1:]<=gt[-1,0])
    rows=[]
    for arm in (False,True):
        h=stored(n,arm)
        for tag in ('init','pre','base'):
            step=velocity(h[tag])[keep];truth=true_step[keep]
            dist=norm(truth);x=truth/np.maximum(dist[:,None],1.e-10)
            error=step-truth;along=(x*error).sum(1)
            offset=norm(step)-dist
            rows.append(dict(route=n,model='online' if arm else 'raw',stage=tag,
                length=dist.sum(),travel_pct=100*offset.sum()/dist.sum(),parallel_pct=100*along.sum()/dist.sum(),
                excess_pct=100*(offset-along).sum()/dist.sum(),orthogonal_mm=rms(norm(error-along[:,None]*x))*1000,
                gain_median=np.median(h['gain']),gain_mean=h['gain'].mean(),usable=len(step)))
    return rows
if __name__=='__main__':
    rows=[]
    for n in FOUR+SPOT+NEW:
        if n in NEW and not Path(f'held/{n}.csv').exists():continue
        rows+=one(n)
    save('stages.csv',rows)
    for r in rows:
        if r['route']in ('sand','spot_hard','easy2','road1','plaza'):print(r['route'],r['model'],r['stage'],np.round([r[k]for k in ('travel_pct','parallel_pct','excess_pct','gain_median')],3))

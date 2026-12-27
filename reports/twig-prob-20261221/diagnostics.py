from summary import *
from correlations import truth
from diagnose import reference,net
from scipy.spatial.transform import Rotation as R
from scipy.stats import spearmanr
from reestimate import MODES
def load_runs(n):
    v=dict(np.load('result/'+n+'-test.npz'))
    v['gyro']=np.load('result/'+n+'-epi.npz')['gyro'].copy()
    v['gyro'][~v['ok_base']]=np.nan
    return v
def analyze(pool):
    out=[];ev=[];det=[];steps=[]
    for n in ROUTES[:4]:
        o,gt=truth(n)
        d=pool(n)
        mask=np.isfinite(gt)&d['ok_base']
        t=o['t'];G,_,up,valid=reference(n,t)
        raw=np.load('result/'+n+'-epi.npz')['gyro']
        judge={}
        for m in ['base','gyro']+[k[3:]for k in d if k.startswith('ok_') and k!='ok_base']:
            r=R.from_rotvec(d[m][mask])
            rel=r*R.from_rotvec(raw[mask]).inv()
            err=np.rad2deg((rel.as_rotvec()*o['axis'][mask]).sum(1)/o['dt'][mask]-gt[mask])
            judge[m]=err
            out.append(dict(route=n,model=m,n=len(err),accepted=int(d.get('ok_'+m,d['ok_base'])[mask].sum()),rmse=np.mean(err**2)**.5,mae=abs(err).mean(),mean=err.mean(),p95=np.percentile(abs(err),95)))
            for key,ts in [('city',310.8),('sand',66.),('sand',116.4),('ponds',112.8)]:
                if n!=key:continue
                j=np.argmin(abs(t-ts))
                s=slice(j,j+10)
                assert mask[s].all()
                v=net(R.from_rotvec(d[m][s]),G[j:j+11],up)
                ev.append(dict(route=n,start=ts,model=m,err=v,used=int(d.get('ok_'+m,d['ok_base'])[s].sum())))
        y=abs(judge['base'])
        f=d['features'][mask]
        for j,k in enumerate(np.flatnonzero(mask)):
            steps.append(dict(route=n,idx=k,time=t[k],along=f[j,0],transverse=f[j,1],expect=f[j,2],**{m:err[j]for m,err in judge.items()}))
        for tag,x in [('along',f[:,0]),('cross',f[:,1]),('normalized',f[:,0]/f[:,2]),('relative',f[:,0]/np.maximum(.6,f[:,3])),('inverse_count',1./f[:,4])]:
            lo,hi=np.array_split(np.argsort(x),4)[::3]
            v=np.array([row for row in read('interventions') if row['route']==n])
            lookup={int(row['idx']):float(row['along'])for row in v}
            a=np.array([lookup.get(i,np.nan) for i in np.flatnonzero(mask)])
            ok=np.isfinite(a)
            det.append(dict(route=n,signal=tag,n=len(y),rank=spearmanr(x,y).statistic,rank_along=spearmanr(x[ok],a[ok]).statistic,low=np.mean(y[lo]**2)**.5,high=np.mean(y[hi]**2)**.5))
    return out,ev,det,steps
if __name__=='__main__':
    a,e,f,s=analyze(load_runs)
    for k,v in [('angles_eval',a),('episodes_eval',e),('detector',f),('yaw_steps',s)]:save(k+'.csv',v)
    for v in [a,e,f]:
        for n in ROUTES[:4]:
            z=[r for r in v if r['route']==n]
            if z:print(n,np.round([r.get('rmse',r.get('err',r.get('rank')))for r in z],4))

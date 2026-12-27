from inputs import *
from transfer_klt import scale,params
from scipy.stats import spearmanr,rankdata
def one(n):
    z=np.load('pixels/'+n+'.npz')['a'].astype(float)
    config=params()
    z=z[(z[:,11]>0)&(z[:,12]>0)]
    ser=np.load('series/'+n+'.npz');a=ser['angles'];v=ser['v10']
    s,p=scale(z[:,6],z[:,7],config)
    out=[];counts=[];score=[];truth_err=[]
    for j in np.split(np.arange(len(z)),np.flatnonzero(np.diff(z[:,0]))+1):
        if len(j)<25:continue
        row=z[j];f=int(row[0,0]);E=abs(row[:,9]);pr=p[j]
        ii=pr.argsort();m=len(ii)//5
        lo=ii[:m];hi=ii[-m:]
        q=a[f]
        vel=np.interp(q[0],v[:,0],v[:,3])
        out.append(dict(route=n,frame=f,t=q[0],count=len(j),risk=np.mean(pr),fb=np.median(row[:,6]),photo=np.median(row[:,7]),epi=np.median(E),p90=np.percentile(E,90),
            low=np.median(E[lo]),high=np.median(E[hi]),sign=np.median(row[:,9]),along=np.median(abs(row[:,10])),
            pnp_deg=q[1],gyro_deg=q[2],turn=q[3],speed=q[4],dv=vel))
        score.append(rankdata(pr)/len(j));truth_err.append(rankdata(E)/len(j))
    def vec(k):return np.array([r[k]for r in out])
    v=vec('risk')
    ranks=rankdata(v)/len(v)
    for r,rank in zip(out,ranks):r['rank']=rank
    d=dict(route=n,points=len(z),used=sum(r['count'] for r in out),frames=len(out),difficult=(ranks>.9).sum(),pnp_valid=np.isfinite(vec('pnp_deg')).sum(),
        rho_inside=np.corrcoef(np.concatenate(score),np.concatenate(truth_err))[0,1],low=np.median(vec('low')),high=np.median(vec('high')),share=(vec('high')>vec('low')).mean())
    for k in ('epi','pnp_deg','gyro_deg','dv','turn','speed','count'):
        y=abs(vec(k));ok=np.isfinite(y)
        d[k+'_rho']=spearmanr(v[ok],y[ok]).statistic
        d[k+'_lo']=np.nanmedian(y[ranks<=.1]);d[k+'_hi']=np.nanmedian(y[ranks>.9])
    return out,d
if __name__=='__main__':
    rows=[];summary=[]
    for n in GT:
        x,r=one(n);rows+=x;summary.append(r)
        print(n,r['frames'],np.round([r[k]for k in ('low','high','rho_inside','epi_rho','pnp_deg_rho','pnp_deg_lo','pnp_deg_hi','dv_rho','turn_rho')],3))
    save('frames.csv',rows);save('frame_summary.csv',summary)

"""Offline evaluation only. Never used to initialize the map."""
from estimate_map import *
from scipy.spatial.transform import Slerp
from scipy.stats import spearmanr
R=Rotation
def chain(x):
    out=[R.identity()]
    for q in R.from_rotvec(x):out.append(out[-1]*q)
    return R.concatenate(out)
def evaluate(n,folder='scores'):
    d=load(n);ref=np.load('inputs/'+n+'-judge.npz')
    gt=ref['gt'];F=Slerp(gt[:,0],R.from_quat(gt[:,4:]))
    ids=np.arange(0,len(d['t']),2) if folder=='short' else d['idx'];t=d['t'][ids];st=ref['stamps']
    keep=(st>=max(t[0],gt[0,0]))&(st<=min(t[-1],gt[-1,0]))
    axis=F(st[keep]).apply(ref['acc'][keep]).mean(0);axis/=np.linalg.norm(axis)
    G=F(t.clip(gt[0,0],gt[-1,0]))
    C=R.from_matrix(d['T'][:3,:3])
    base=R.from_quat(d['pre'][ids,4:])
    gyro=chain(d['gyro'])[ids]
    klt=chain(np.where(np.isfinite(d['klt']),d['klt'],d['gyro']))[ids]
    out=[]
    for r in read(folder+'/'+n+'.csv'):
        i,j=int(r['i']),int(r['j'])
        if t[i]<gt[0,0] or t[j]>gt[-1,0]:continue
        def error(q):
            a=(G[i]*q*G[j].inv()).as_quat()
            return (np.rad2deg(2*np.arctan2(np.dot(a[:3],axis),a[3]))+180.)%360.-180.
        def rel(X):return error(X[i].inv()*X[j])
        map_error=error(C*R.from_quat([float(r[k])for k in ['qx','qy','qz','qw']])*C.inv()) if int(r['count']) else np.nan
        out.append(dict(route=n,hop=j-i,idx=i,time=t[i],span=t[j]-t[i],size=int(r['size']),noise=int(r['noise']),
            speed=np.linalg.norm(d['pre'][ids[j],1:4]-d['pre'][ids[i],1:4])/(t[j]-t[i]),
            gyro=rel(gyro),klt=rel(klt),pre=rel(base),icp=map_error,
            sd=float(r['sd']),overlap=float(r['overlap']),count=int(r['count']),cost=float(r['cost']),
            klt_fraction=np.mean(np.isfinite(d['klt'][ids[i]:ids[j],0]))))
    return out
def metrics(rows):
    out=[]
    for n in ['all']+ROUTES:
        for hop in sorted(set(x['hop']for x in rows)):
            for size in (1,3):
                r=[x for x in rows if (n=='all'or x['route']==n)and x['hop']==hop and x['size']==size and x['noise']==0]
                if not r:continue
                q={k:np.array([x[k]for x in r])for k in ['pre','gyro','klt','icp','speed','sd','overlap','klt_fraction']}
                for category,selected in [('all',q['speed']>=0),('moving',q['speed']>=.5),('slow',q['speed']<.5),('support',(q['speed']>=.5)&(q['overlap']>=.2)&(q['sd']<=.5)),('complete',(q['speed']>=.5)&(q['klt_fraction']==1))]:
                    m=np.isfinite(q['icp'])&selected
                    v=dict(route=n,hop=hop,size=size,section=category,total=selected.sum(),valid=m.sum())
                    for tag in ('pre','gyro','klt','icp'):
                        x=q[tag][m]
                        v[tag]=np.mean(x**2)**.5 if len(x)else np.nan
                        v[tag+'_med']=np.median(abs(x)) if len(x)else np.nan
                    v['win']=np.mean(abs(q['icp'][m])<abs(q['pre'][m])) if m.any()else np.nan
                    v['corr']=spearmanr(q['icp'][m],q['klt'][m]).statistic if m.sum()>=10 else np.nan
                    out.append(v)
    return out
def main(folder='scores'):
    a=sum([evaluate(n,folder)for n in ROUTES],[]);save(folder+'/steps.csv',a);b=metrics(a);save(folder+'/summary.csv',b)
    for r in b:
        if r['route']=='all'and r['size']==3:
            print(r['hop'],r['section'],r['valid'],r['total'],np.round([r[k]for k in ('pre','gyro','klt','icp','pre_med','icp_med','win','corr')],3))
    return a
if __name__=='__main__':main()

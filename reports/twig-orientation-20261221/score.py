from horizon import *
from scipy.spatial.transform import Slerp
def yaw(q,up):
    a=q.as_quat()
    return (np.rad2deg(2*np.arctan2(dot(a[:3],up),a[3]))+180)%360-180
def tilt(a,b):
    return np.rad2deg(np.arccos(np.clip(dot(a,b),-1,1)))
def score(n):
    d=load(n);idx=d['idx'];t=d['t'][idx];judge=np.load('inputs/'+n+'-judge.npz')
    gt=judge['gt'];F=Slerp(gt[:,0],R.from_quat(gt[:,4:]))
    st=judge['stamps'];valid=(st>=max(t[0],gt[0,0]))&(st<=min(t[-1],gt[-1,0]))
    up=unit(F(st[valid]).apply(judge['acc'][valid]).mean(0))
    keep=(t>=gt[0,0])&(t<=gt[-1,0]);G=F(t.clip(gt[0,0],gt[-1,0]))
    planes=np.array([[float(r[k])for k in ('nx','ny','nz')]for r in read('planes.csv')if r['route']==n])
    gt_norm=(G*R.from_matrix(d['T'][:3,:3])).apply(planes)
    P=np.load('inputs/'+n+'-base.npy')[idx];B=R.from_quat(P[:,4:])
    chain=[R.identity()]
    for q in R.from_rotvec(d['gyro']):chain.append(chain[-1]*q)
    gyro=R.concatenate(chain)[idx]
    out=[]
    for r in read('corrections.csv'):
        if r['route']!=n:continue
        i,j=int(r['i']),int(r['j'])
        if i<2 or not (keep[i] and keep[j]):continue
        speed=np.linalg.norm(d['pre'][idx[j],1:4]-d['pre'][idx[i],1:4])/(t[j]-t[i])
        if speed<.5:continue
        def err(p):return G[i]*p[i].inv()*p[j]*G[j].inv()
        gb=err(B);gg=err(gyro)
        u=np.array([float(r[k])for k in ('ux','uy','uz')])
        o=dict(route=n,hop=j-i,i=i,j=j,speed=speed,time=t[i],tilt=tilt(gt_norm[j],up),
              road=tilt(gt_norm[i],gt_norm[j]),base_t=tilt(gb.apply(up),up),gyro_t=tilt(gg.apply(up),up),
              base=yaw(gb,up),gyro=yaw(gg,up))
        for tag in ('all','far'):
            a=float(r[tag]);o[tag]=np.nan
            if np.isfinite(a):
                q=G[i]*B[i].inv()*R.from_rotvec(u*a)*B[j]*G[j].inv()
                o[tag]=yaw(q,up)
            o[tag+'_sd']=float(r[tag+'_sd'])
        out.append(o)
    return out
def metrics(rows):
    results=[]
    for n in ['total']+ROUTES:
        for gap in (1,3,5,10):
            r=[q for q in rows if q['hop']==gap and (n=='total' or n==q['route'])]
            for tag in ['road','all','far','both']:
                use=[q for q in r if (np.isfinite(q['all']) and np.isfinite(q['far']))] if tag=='both' else [q for q in r if np.isfinite(q[tag])]
                if not use:continue
                keys=['base_t','gyro_t','road','tilt']if tag=='road'else ['base','gyro']+(['all','far']if tag=='both'else [tag])
                out=dict(route=n,hop=gap,method=tag,total=len(r),valid=len(use))
                x=np.array([[q[k]for k in keys]for q in use])
                for i,k in enumerate(keys):
                    out[k]=np.sqrt(np.mean(x[:,i]**2))
                    out[k+'_median']=np.median(abs(x[:,i]))
                out['win']=np.mean(abs(x[:,2])<abs(x[:,0]))
                results.append(out)
                if n=='total' or gap==1:print(n,gap,tag,len(use),len(r),np.round([out[k] for k in keys]+[out[keys[2]+'_median'],out['win']],4))
    columns=dict.fromkeys(k for r in results for k in r)
    save('summary.csv',[dict(columns,**v)for v in results])
if __name__=='__main__':
    rows=sum(map(score,ROUTES),[]);save('steps.csv',rows);metrics(rows)

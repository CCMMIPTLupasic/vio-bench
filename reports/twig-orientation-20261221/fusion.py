"""Estimate a scalar Kalman-style coefficient from other routes, with correlated errors."""
from build import *
def rms(x):return np.sqrt(np.mean(np.square(x)))
def assess(records,tag):
    out=[]
    d=np.array([float(r[tag+'_d'])for r in records])
    e=np.array([float(r['gyro'])for r in records])
    name=np.array([r['route']for r in records])
    for n in ROUTES:
        train=(name!=n)&np.isfinite(d)
        k=-np.sum(d[train]*e[train])/np.sum(d[train]**2)
        for i in np.flatnonzero(name==n):
            v=d[i] if np.isfinite(d[i]) else 0.
            out.append(dict(route=n,i=records[i]['i'],method=tag,k=k,active=int(np.isfinite(d[i])),gyro=e[i],base=records[i]['base'],diff=v,fused=e[i]+k*v))
    return out
def metrics(rows):
    out=[]
    for n in ['total']+ROUTES:
        for tag in ['imu','imu_far']:
            q=[r for r in rows if r['method']==tag and (n=='total'or r['route']==n)]
            for span in (1,10,20):
                seq=[[q[i+j] for j in range(span)]for i in range(len(q)-span+1) if q[i]['route']==q[i+span-1]['route'] and int(q[i+span-1]['i'])==int(q[i]['i'])+span-1]
                if not seq:continue
                g,b,f=[np.array([sum(float(r[col])for r in v)for v in seq])for col in ['gyro','base','fused']]
                out.append(dict(route=n,model=tag,span=span,count=len(g),active=sum(r['active']for r in q),k=q[0]['k']if n!='total' else '',gyro=rms(g),fused=rms(f),base=rms(b),pct=100*(rms(f)/rms(g)-1)))
                if span==1 or n=='total':print(n,tag,span,len(g),out[-1]['active'],np.round([q[0]['k'],rms(g),rms(f),out[-1]['pct']],5))
    return out
if __name__=='__main__':
    rows=sum([assess(read('isolate.csv'),tag)for tag in ['imu','imu_far']],[])
    save('fusion.csv',rows);save('fusion_summary.csv',metrics(rows))

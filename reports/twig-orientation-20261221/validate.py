from score import *
from fusion import rms
def verify():
    rng=np.random.default_rng(42)
    X=rng.uniform([-6,-5,24],[6,5,50],(200,3));K=load('sand')['K']
    p=np.array([.1,.05,4.]);v=unit(np.array([.05,-1,.03]))
    q=R.from_rotvec([.01,.07,-.002]);angle=.002
    def proj(x):return x[:,:2]/x[:,2:]*K.diagonal()[:2]+K[:2,2]
    m=np.c_[proj(X),proj(q.inv().apply(X-p))]
    r=solve(m,K,R.from_rotvec(-v*angle)*q,p,v)
    for k in ('all','far'):np.testing.assert_allclose(r[k],angle,atol=1.e-7)
    from road import plane
    h=Builder(K,(400,640),1)
    z=-1.85/np.minimum(-.001,dot(h.ray,v))
    est,_,_=plane(Builder(K,(400,640)).build(z).grid,63.4)
    np.testing.assert_allclose(est,v,atol=1.e-6)
    print('Synthetic geometry OK')
    x={(r['route'],r['i']):r for r in read('updates.csv')}
    for r in read('isolate.csv'):
        p=x[r['route'],r['i']]
        for k in ('imu','imu_far'):
            np.testing.assert_allclose(np.rad2deg(float(p[k])),float(r[k+'_d']),equal_nan=True)
    print('Matches checked',len(x))
def exact(n):
    d=load(n);ids=d['idx'];t=d['t'][ids];a=np.load('inputs/'+n+'-judge.npz')
    gt=a['gt'];F=Slerp(gt[:,0],R.from_quat(gt[:,4:]))
    st=a['stamps'];valid=(st>=max(t[0],gt[0,0]))&(st<=min(t[-1],gt[-1,0]))
    up=unit(F(st[valid]).apply(a['acc'][valid]).mean(0))
    G=F(t.clip(gt[0,0],gt[-1,0]))
    B=R.from_quat(np.load('inputs/'+n+'-base.npy')[ids,4:])
    gyro=[R.identity()]
    for x in R.from_rotvec(d['gyro']):gyro.append(gyro[-1]*x)
    gyro=R.concatenate(gyro)[ids]
    ks={r['model']:float(r['k'])for r in read('fusion_summary.csv')if r['route']==n and r['span']=='1'}
    records={int(r['i']):r for r in read('updates.csv') if r['route']==n}
    outputs=[]
    for i in records:
        g=R.identity();b=R.identity();f=R.identity()
        for j in range(i+1,min(len(t),i+21)):
            if j-1 not in records:break
            r=records[j-1];u=B[j-1].inv().apply([float(r[k])for k in ('ux','uy','uz')])
            inc=gyro[j-1].inv()*gyro[j];g=g*inc
            def correction(tag):
                v=float(r[tag]);return R.from_rotvec(u*ks[tag]*v) if np.isfinite(v)else R.identity()
            b=b*correction('imu')*inc;f=f*correction('imu_far')*inc
            if j-i in (1,10,20):
                def err(q):return yaw(G[i]*q*G[j].inv(),up)
                outputs.append(dict(route=n,span=j-i,i=i,gyro=err(g),all=err(b),far=err(f),base=err(B[i].inv()*B[j])))
    return outputs
if __name__=='__main__':
    verify()
    data=sum(map(exact,ROUTES),[]);save('exact.csv',data);out=[]
    for n in ['total']+ROUTES:
        for span in (1,10,20):
            rows=[r for r in data if r['span']==span and (r['route']==n or n=='total')]
            v={k:rms([r[k]for r in rows])for k in ('gyro','all','far','base')}
            out.append(dict(route=n,span=span,windows=len(rows),**v))
            print(n,span,len(rows),np.round(list(v.values()),5))
    save('exact_summary.csv',out)

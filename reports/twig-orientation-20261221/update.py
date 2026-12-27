"""Generate instantaneous heading updates after each completed interval. No GT required at inference."""
from horizon import *
def observations(n):
    d=load(n);ids=d['idx'];P=np.load('inputs/'+n+'-base.npy')[ids]
    B=R.from_quat(P[:,4:]);T=d['T'];C=R.from_matrix(T[:3,:3])
    pos=P[:,1:4]+B.apply(T[:3,3])
    gyro=[R.identity()]
    for x in R.from_rotvec(d['gyro']):gyro.append(gyro[-1]*x)
    gyro=R.concatenate(gyro)[ids]
    x=np.load('pairs/'+n+'.npz')['matches']
    out=[]
    for r in read('corrections.csv'):
        if r['route']!=n:continue
        i,j=int(r['i']),int(r['j'])
        if j-i!=1 or i<2:continue
        v=d['pre'][ids[j],1:4]-d['pre'][ids[i],1:4]
        if np.linalg.norm(v)/(P[j,0]-P[i,0])<.5:continue
        u=np.array([float(r[k])for k in ('ux','uy','uz')])
        a=x[(x[:,0]==i)&(x[:,1]==j),2:]
        rg=gyro[i].inv()*gyro[j]
        cam=B[i]*C
        m=solve(a,d['K'],C.inv()*rg*C,cam.inv().apply(pos[j]-pos[i]),cam.inv().apply(u))
        q=(B[i]*rg*B[j].inv()).as_quat()
        delta=(2*np.arctan2(dot(q[:3],u),q[3])+np.pi)%(2*np.pi)-np.pi
        out.append(dict(route=n,i=i,j=j,end=ids[j],ux=u[0],uy=u[1],uz=u[2],diff=delta,imu=m['all'],imu_far=m['far']))
    return out
def apply(n,method,k):
    x=np.load('inputs/'+n+'-base.npy')
    if method=='base':return x
    R0=R.from_quat(x[:,4:]);delta=R.identity();out=x.copy()
    changes={int(r['end']):r for r in read('updates.csv') if r['route']==n}
    for i in range(1,len(x)):
        out[i,1:4]=out[i-1,1:4]+delta.apply(x[i,1:4]-x[i-1,1:4])
        if i in changes:
            r=changes[i];v=float(r[method])
            if np.isfinite(v):
                u=np.array([float(r[t])for t in ('ux','uy','uz')])
                delta=delta*R.from_rotvec(u*(float(r['diff'])+k*v))
        out[i,4:]=(delta*R0[i]).as_quat()
    return out
if __name__=='__main__':
    save('updates.csv',sum(map(observations,ROUTES),[]))

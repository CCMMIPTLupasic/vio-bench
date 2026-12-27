from engine import *
from horizon import unit
from scipy.spatial.transform import Slerp
from native.gravity_window import ForceIntegral
def axes(ref,b,span=6.5,chord=.5):
    """Mean transported specific force, raw and after subtracting visual acceleration."""
    t=b[:,0];s=ref['stamps'];F=ForceIntegral(s,ref['acc']);I=[];J=[]
    for ti,r in zip(t,R.from_quat(b[:,4:])):
        F.advance(ti,r);I.append(F.impulse.copy());J.append(F.second.copy())
    I,J=np.array(I),np.array(J)
    j=np.minimum(np.arange(len(t)),t.searchsorted(t-chord))
    l=t.searchsorted(t-span)
    V=(J-J[j]-b[:,1:4]+b[j,1:4])/np.maximum(.001,t-t[j])[:,None]
    u=unit(I-I[l]);u[0]=[0,-1,0]
    v=unit(V-V[l]);v[l==0]=u[l==0]
    return dict(raw=u,comp=v,life=unit(I))
def angle(q,u):
    a=q.as_quat()
    return (2*np.arctan2(np.sum(a[...,:3]*u,axis=-1),a[...,3])+np.pi)%(2*np.pi)-np.pi
def chain(x):
    out=[R.identity()]
    for q in R.from_rotvec(np.nan_to_num(x)):out.append(out[-1]*q)
    return R.concatenate(out)
def gain():
    here=os.getcwd();os.chdir(OLD)
    try:return value()
    finally:os.chdir(here)
def pilot(n):
    w=Replay(n);B=R.from_quat(w.b[:,4:]);raw=chain(w.raw)
    a=axes(w.ref,w.b);d=read('updates.csv');c=gain()
    k=next(float(r['k'])for r in read('fusion_summary.csv')if r['route']==n and r['span']=='1'and r['model']=='imu_far')
    gt=w.ref['gt'];F=Slerp(gt[:,0],R.from_quat(gt[:,4:]))
    st=w.ref['stamps'];t=w.b[:,0];ok=(st>=max(t[0],gt[0,0]))&(st<=min(t[-1],gt[-1,0]))
    u=unit(F(st[ok]).apply(w.ref['acc'][ok]).mean(0))
    G=F(t.clip(gt[0,0],gt[-1,0]));a['oracle']=(B*G.inv()).apply(u)
    variants=['orig','comp','life','cal','both','no_vis','oracle']
    updates={tag:np.zeros((len(B),3))for tag in variants}
    trace=[]
    for r in d:
        if r['route']!=n or not np.isfinite(float(r['imu_far'])):continue
        i,j=int(r['i'])*8,int(r['end']);v=float(r['imu_far'])
        old=np.array([float(r[f'u{k}']) for k in 'xyz'])
        gyro=raw[i].inv()*raw[j];delta=B[i]*gyro*B[j].inv()
        turn=B[i].apply(gyro.as_rotvec())
        record=dict(route=n,t=t[j],gyro_err=np.rad2deg(angle(G[i]*gyro*G[j].inv(),u)),base_err=np.rad2deg(angle(G[i]*B[i].inv()*B[j]*G[j].inv(),u)))
        for tag in variants:
            axis=old if tag in ('orig','cal') else a[tag if tag in a else 'comp'][i]
            diff=angle(delta,axis)
            corr=c*(turn@axis) if tag in ('both','no_vis','cal')else 0.
            lam=0 if tag=='no_vis'else k
            step=diff+lam*v+(1-lam)*corr
            updates[tag][j]=step*axis
            record[tag]=np.rad2deg(step)
            record[tag+'_tilt']=np.rad2deg(np.arccos(np.clip(axis@a['oracle'][i],-1,1)))
        trace.append(record)
    save('trace/'+n+'-axis.csv',trace)
    for tag in variants:
        seq=rotate(w.b,chain(updates[tag][1:]))
        w.evaluate(tag,seq)
    save('trace/'+n+'-pilot.csv',w.results);return w.results
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:save('pilot.csv',sum(pool.map(pilot,['sand','ponds','m3ed','city']),[]))

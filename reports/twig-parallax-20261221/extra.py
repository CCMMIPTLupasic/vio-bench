from angles import pairs,R,fused
from pathlib import Path
import numpy as np
from directional import fit
from reestimate import residual
from scipy.spatial.transform import Slerp
from replay import save
from concurrent.futures import ProcessPoolExecutor
EXTRA=('long','penno','penno_night','hall_day','hall_night','ritten','spot_easy','spot_hard')
def prepare(n):
    src=Path('../twig-scale-night-20261221')
    D=dict(np.load(src/f'signals/{n}-obs.npz'))
    aux=np.load(src/f'frames/{n}/imu.npz')
    pre=np.load(src/(f'spot/{n}-1.5-plain.npz' if n.startswith('spot')else f'fresh/{n}.npz'))['base']
    np.testing.assert_array_equal(pre[:,0],D['t'])
    gt=np.load(src/f'frames/{n}/reference.npz')['gt']
    np.savez_compressed('extra/'+n+'.npz',**D,fb=aux['fb'],pre=pre,gt=gt,acc=aux['acc'])
def get(n):
    D=dict(np.load('extra/'+n+'.npz'));K=D['K'];T=D['T'];C=R.from_matrix(T[:3,:3]);t=D['t']
    obs=np.split(D['rows'].astype(float),D['cut'][:-1])
    pre=D['pre'];fb=float(D['fb'])
    rot=R.from_quat(pre[:,4:]);cam=rot*C
    p=pre[:,1:4]+rot.apply(T[:3,3])
    gt=D['gt'];F=Slerp(gt[:,0],R.from_quat(gt[:,4:]))
    st=D['stamps'];valid=(st>=max(t[0],gt[0,0]))&(st<=min(t[-1],gt[-1,0]))
    up=F(st[valid]).apply(D['acc'][valid]).mean(0);up/=np.linalg.norm(up)
    G=F(t.clip(gt[0,0],gt[-1,0]))
    rows=[]
    for k in range(len(t)-1):
        if t[k]<gt[0,0] or t[k+1]>gt[-1,0]:continue
        U,pts=pairs(k,D,T,t,obs)
        if U is None or min(map(len,pts))<20:continue
        raw=C*R.from_matrix(U).inv()*C.inv()
        def yaw(q):
            return np.rad2deg((G[k]*q*G[k+1].inv()).as_rotvec()@up)/(t[k+1]-t[k])
        a=dict(route=n,idx=k,gyro=yaw(raw))
        for mode in ('base','softpoint','shuffle'):
            steps=[]
            for j,(v,H) in enumerate(zip(pts,[U,U.T])):
                l=k+j;h=k+1-j
                ext=residual(v,H,K,cam[h].inv().apply(p[l]-p[h]),fb)[0]
                if mode=='shuffle':ext=np.random.default_rng(len(ext)+421).permutation(ext)
                rv=fit(v[:,2:4],v[:,4:6],v[:,6]*fb,K,H,mode='softpoint' if mode=='shuffle'else mode,excess=ext)
                if rv is None:break
                r=R.from_rotvec(rv)*R.from_matrix(H);steps.append(C*(r if j else r.inv())*C.inv())
            if mode=='base' and len(steps)<2:break
            a[mode]=yaw(fused(*steps)) if len(steps)==2 else a['base']
            a[mode+'_used']=int(len(steps)==2)
        if 'base'in a:rows.append(a)
    out=[]
    for m in ['base','gyro','softpoint','shuffle']:
        y=np.array([r[m]for r in rows])
        out.append(dict(route=n,model=m,total=len(t)-1,n=len(y),used=sum(v.get(m+'_used',1)for v in rows),
                        rmse=np.mean(y*y)**.5 if len(y) else np.nan,mae=abs(y).mean() if len(y) else np.nan))
    print(n,len(t)-1,len(rows),np.round([r['rmse']for r in out],4),flush=True)
    return rows,out
if __name__=='__main__':
    Path('extra').mkdir(exist_ok=True)
    for n in EXTRA:
        if not Path('extra/'+n+'.npz').exists():prepare(n)
    with ProcessPoolExecutor(max_workers=3)as pool:
        a,b=zip(*pool.map(get,EXTRA));save('extra_steps.csv',sum(a,[]));save('extra_scores.csv',sum(b,[]))

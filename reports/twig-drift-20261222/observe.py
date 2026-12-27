"""Generate sensor inputs separately from labels. Fit corrections only from designated calibration routes."""
from gravity import *
from angular import camera_rotation
from extra_pairs import EXTRA
from horizon import solve
CAL=EXTRA[:6]
def material(n):
    if n in EXTRA:
        ref=dict(np.load(OLD/f'extra/{n}.npz'))
        b=ref['pre'];K,T=ref['K'],ref['T'];C=R.from_matrix(T[:3,:3])
        raw=[]
        for t0,t1 in zip(b[:-1,0],b[1:,0]):
            m=camera_rotation(t0,t1,ref['stamps'],ref['rates'],T)
            raw.append((C*R.from_matrix(m).inv()*C.inv()).as_rotvec() if m is not None else np.full(3,np.nan))
        raw=np.array(raw)
    else:
        w=Replay(n,[421]);b=w.b;raw=w.raw;ref=w.ref;K,T=w.K,w.T
    return ref,b,K,T,raw
def inputs(n,ref,b,K,T,raw,phase=0,pairs=None):
    t=b[:,0];B=R.from_quat(b[:,4:]);cam=B*R.from_matrix(T[:3,:3]);p=b[:,1:4]+B.apply(T[:3,3])
    gyro=chain(raw);ax=axes(ref,b)
    if pairs is None:pairs=np.load(('shift/'+n+str(phase) if phase else 'pairs/'+n)+'.npz')['matches']
    out=[]
    for j in range(24+phase,len(b),8):
        i=j-8;k=i//8;dt=t[j]-t[i]
        if not np.isfinite(raw[i:j]).all():continue
        disp=cam[i].inv().apply(p[j]-p[i])
        speed=np.linalg.norm(ref['pre'][j,1:4]-ref['pre'][i,1:4])/dt
        m=pairs[(pairs[:,0]==k)&(pairs[:,1]==k+1),2:]
        rg=gyro[i].inv()*gyro[j];C=R.from_matrix(T[:3,:3])
        d=B[i]*rg*B[j].inv()
        u=ax['comp'][i]; turn=rg.as_rotvec()@B[i].inv().apply(u)
        diff=angle(d,u)
        o=dict(route=n,i=i,j=j,t=t[j],dt=dt,speed=speed,ux=u[0],uy=u[1],uz=u[2],diff=np.rad2deg(diff),turn=np.rad2deg(turn))
        v=solve(m,K,C.inv()*rg*C,disp,cam[i].inv().apply(u))
        for tag in ['far','all']:
            o[tag]=np.rad2deg(v[tag]);o[tag+'_sd']=v[tag+'_sd'];o[tag+'_n']=v[tag+'_n']
        out.append(o)
    return out
def labels(n,ref,b,raw,rows):
    t=b[:,0];B=R.from_quat(b[:,4:]);gyro=chain(raw)
    gt=ref['gt'];F=Slerp(gt[:,0],R.from_quat(gt[:,4:]))
    st=ref['stamps'];ok=(st>=max(t[0],gt[0,0]))&(st<=min(t[-1],gt[-1,0]))
    u=unit(F(st[ok]).apply(ref['acc'][ok]).mean(0))
    G=F(t.clip(gt[0,0],gt[-1,0]))
    out=[]
    for r in rows:
        i,j=r['i'],r['j']
        if t[i]<gt[0,0]or t[j]>gt[-1,0]:continue
        def err(p):return np.rad2deg(angle(G[i]*p[i].inv()*p[j]*G[j].inv(),u))
        out.append(dict(route=n,i=i,gyro=err(gyro),base=err(B)))
    return out
def one(n):
    ref,b,K,T,raw=material(n);rows=inputs(n,ref,b,K,T,raw)
    save('signals/'+n+'.csv',rows)
    save('signals/'+n+'-judge.csv',labels(n,ref,b,raw,rows))
    print(n,len(rows),flush=True)
def matrix(names,tag='far',match=False):
    a=[]
    for n in names:
        y={int(r['i']):r for r in read('signals/'+n+'-judge.csv')}
        for r in read('signals/'+n+'.csv'):
            k=int(r['i'])
            if k not in y or float(r['speed'])<.5:continue
            if match and not np.isfinite(float(r[tag])):continue
            a.append([float(y[k]['gyro']),float(y[k]['base']),float(r['diff']),float(r[tag]),float(r['turn']),float(r[tag+'_sd']),float(r['dt'])])
    return np.array(a).T
def calibration(names,tag,c):
    gy,_,_,d,turn,*_=matrix(names,tag,True)
    y=gy+c*turn;x=d-c*turn
    return -np.dot(y,x)/np.dot(x,x)
def print_stats():
    c=gain();print('gain',c)
    for n in EXTRA+FOUR:
        if not len(matrix([n],'far',True)):continue
        y,b,f,d,w,s,t=matrix([n],'far',True)
        print(n,len(y),np.round([*np.sqrt(np.mean(np.array([y,y+c*w,y+d,b])**2,axis=1)),np.mean(y+c*w),np.mean(y+d),calibration([n],'far',c),np.median(s)],4))
    for mode in ('far','all'):
        print(mode,[calibration(CAL,mode,a) for a in [0.,c]])
if __name__=='__main__':
    Path('signals').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3)as pool:list(pool.map(one,EXTRA+FOUR))
    print_stats()

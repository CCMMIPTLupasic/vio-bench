"""KLT + gyro control. No graph, no reference data until scoring."""
from release_test import *
from camera_trials import observed,scenarios
from scipy.spatial.transform import Rotation as Rot
from tools.native_joint.motion_bias import integrate
from memory import keep
from geometry import estimate
dest=Path('klt');dest.mkdir(exist_ok=True)
records=('sand','ponds','city','long','penno')
def solve(rows,K,R,aa,bb):
    A=[];b=[];f=np.diag(K)[:2]
    # q is the translation of the second camera in first-camera axes.
    for i,j,U,S in [(aa,bb,R.T,-R.T),(bb,aa,R,np.eye(3))]:
        a=rows[(rows[:,0]==i)&(rows[:,1]==j)]
        if len(a)==0:continue
        X=((a[:,2:4]-K[:2,2])/f)@U[:,:2].T+U[:,2]
        y=(a[:,4:6]-K[:2,2])/f
        M=np.zeros((len(a),2,3))
        M[:,0,0]=f[0];M[:,1,1]=f[1];M[:,:,2]=-y*f
        A.append((M@S)*a[:,6,None,None])
        b.append(-np.einsum('ijk,ik->ij',M,X))
    if not b or sum(map(len,b))<12:return None
    A=np.vstack(A);b=np.vstack(b)
    prior=1./(1.+(A*A).sum((1,2))/1000)
    w=prior
    for s in (5.,3.,1.5,1.5,1.5,1.5):
        H=np.einsum('ijk,ijl,i->kl',A,A,w)
        rhs=np.einsum('ijk,ij,i->k',A,b,w)
        if np.linalg.cond(H)>1.e5:return None
        q=np.linalg.solve(H,rhs)
        r2=((A@q-b)**2).sum(1)
        w=prior/(1.+r2/(s*s))
    if (r2<9).sum()<12 or np.linalg.norm(q)>6:return None
    return q
def initialize(D,obs):
    t=D['t'];T=D['T'];C=T[:3,:3]
    R=integrate(t,D['stamps'],D['rates'])
    p=np.zeros((len(t),3));ok=[];vel=np.zeros(3);last=-np.inf
    for i in range(len(t)-1):
        new=(R[i].inv()*R[i+1]).as_matrix()
        q=solve(obs[i//2],D['K'],C.T@new@C,i%2,i%2+1)
        ok.append(q is not None)
        dt=t[i+1]-t[i]
        if q is not None:
            vel=(C@q+T[:3,3]-new@T[:3,3])/dt
            last=t[i+1]
        elif t[i+1]-last>.36+1.e-6:vel=np.zeros(3)
        p[i+1]=p[i]+R[i].apply(vel*dt)
    return np.c_[t,p,R.as_quat()],np.array(ok)
def trial_klt(n,scenario):
    fn=dest/f'{n}-{scenario}.csv'
    if fn.is_file():return
    st=time.time()
    path=Path('frames')/n;aux=dict(np.load(path/'imu.npz'))
    fb=float(aux['fb']);cams[n]=(fb,1.5)
    if scenario=='clean':D,obs=read(n)
    else:D,obs=observed(n,scenario)
    t=D['t'];D.update(acc=aux['acc'])
    F=np.load('camera/'+n+'-'+scenario+'.npz')
    qs=[]
    for tag in ('base','retain0.05'):
        u,v=(keep(t[2::2],F[key],tag,None) for key in ('all','pixel6'))
        qs.append(np.where(u*v>0,np.sign(u)*np.minimum(abs(u),abs(v)),0.))
    init,ok=initialize(D,obs)
    tuning=streaming.StreamTuning(**e.lock['parameters']['stream_tuning'])
    streams=[streaming.PoseStream(D['T'],D['K'],D['stamps'],D['rates'],D['acc'],tuning=tuning) for _ in range(3)]
    for s,q in zip(streams[1:],qs):
        s.enable_stereo_guard(fb,limit=.20)
        read_cue=iter(q)
        s.stereo_guard.update=lambda *args,it=read_cue:tuple(next(it))
    rows=[[],[],[]]
    for i,x in enumerate(init):
        image=cv2.imread(str(path/f'{i:05d}-0.png'),0)
        if image is None:raise FileNotFoundError(i)
        for out,s in zip(rows,streams):
            out.extend(s.push(x,x,image,lambda:obs[(i-2)//2]))
    poses=dict(zip(['base','guard','retain'],map(np.array,rows)))
    for s in streams:assert not s.flush()
    np.savez_compressed(dest/f'{n}-{scenario}.npz',init=init,valid=ok,**poses)
    gt=np.load(path/'reference.npz')['gt'] if n in ('long','penno') else load(n)['gt']
    a=dict(gt=gt,lever=np.zeros(3),live=init)
    result=[]
    for tag,p in [('raw',init),*poses.items()]:
        r=e.score(a,p)
        result.append(dict(route=n,scenario=scenario,method=tag,missed=int((~ok).sum()),coverage_pct=100*ok.mean(),bias_updates=streams[0].course.count,**r))
    save(str(fn),result)
    print(time.strftime('%H:%M:%S'),n,scenario,round(time.time()-st,1),round(ok.mean()*100,1),[round(r['ape'],3) for r in result],flush=True)
if __name__=='__main__':
    for typ in sys.argv[1:] or scenarios:
        for n in records:
            if (dest/'stop').exists():raise SystemExit()
            trial_klt(n,typ)

"""Use identical KLT-only front end and unmodified body calibration on new intervals."""
from klt_only import *
from response import estimates,newcue,rules
from experiment_offset import independent
from tools.native_joint import motion_bias
import traceback,inspect,warnings
fresh=('hall_day','hall_night','penno_night','ritten')
more=Path('fresh');more.mkdir(exist_ok=True)
def stable_bias():
    code=inspect.getsource(motion_bias.fit_bias).replace('X@z',"np.einsum('ij,j->i',X,z)").replace('X.T @ (w[:, None]*X)',"np.einsum('ij,ik,i->jk',X,X,w)").replace('X.T @ (w*yi)',"np.einsum('ij,i,i->j',X,w,yi)")
    ns={'np':np};exec(code,ns)
    motion_bias.fit_bias=ns['fit_bias']
def setup(n):
    path=Path('frames')/n;aux=dict(np.load(path/'imu.npz'))
    fb=float(aux['fb']);cams[n]=(fb,1.5)
    if not (folder/(n+'-obs.npz')).exists():record(n)
    D,obs=read(n)
    D.update(acc=aux['acc'],fb=fb)
    return D,obs
def reference(n):
    if n in ('sand','ponds','city'):return load(n)['gt']
    return np.load(Path('frames')/n/'reference.npz')['gt']
def stream(D):
    tuning=streaming.StreamTuning(**e.lock['parameters']['stream_tuning'])
    return streaming.PoseStream(D['T'],D['K'],D['stamps'],D['rates'],D['acc'],tuning=tuning)
def pixel(n,i):
    image=cv2.imread(str(Path('frames')/n/f'{i:05d}-0.png'),0)
    if image is None:raise FileNotFoundError(n,i)
    return image
def ready(n):
    t0=time.time();D,obs=setup(n)
    init,ok=initialize(D,obs);t=D['t'][2::2]
    states=dict(base=stream(D),guard=stream(D))
    states['guard'].enable_stereo_guard(D['fb'],limit=.20)
    g=folder/(n+'-res.npz')
    if not g.exists():
        z=estimates(n,D,obs);np.savez_compressed(g,z=z,t=t)
    else:z=np.load(g)['z']
    for rule in rules:
        q=newcue(t,z,rule)[:,1:]
        s=stream(D);s.enable_stereo_guard(D['fb'],limit=.20)
        s.stereo_guard.update=lambda *args,it=iter(q):tuple(next(it))
        states[rule]=s
    if n in fresh:
        tmp=np.array([keep(t,estimate(n,D,obs,dict(parallax=h)),'retain0.05',None) for h in (0.,6.)])
        u,v=tmp;q=np.where(u*v>0,np.sign(u)*np.minimum(abs(u),abs(v)),0.)
        s=stream(D);s.enable_stereo_guard(D['fb'],limit=.20)
        s.stereo_guard.update=lambda *args,it=iter(q):tuple(next(it))
        states['retain']=s
    y={key:[] for key in states}
    for i,x in enumerate(init):
        image=pixel(n,i)
        for key,s in states.items():y[key].extend(s.push(x,x,image,lambda:obs[(i-2)//2]))
    paths={key:np.array(value) for key,value in y.items()}
    e.validate(paths.pop('none'),paths['guard'])
    if n in records:
        check=np.load(dest/f'{n}-clean.npz')
        for k in ('base','guard'):e.validate(paths[k],check[k])
    np.savez_compressed(more/(n+'.npz'),init=init,valid=ok,**paths)
    gt=reference(n);a=dict(gt=gt,lever=np.zeros(3),live=init)
    rows=[]
    for tag,p in [('raw',init),*paths.items()]:
        metrics=e.score(a,p);count,ape=independent(a,p)
        assert count==metrics['paired'] and abs(ape-metrics['ape'])<1.e-7
        rows.append(dict(route=n,method=tag,start=init[0,0],end=init[-1,0],input_frames=len(np.load(Path('frames')/n/'imu.npz')['clock']),missed=int((~ok).sum()),coverage_pct=100*ok.mean(),bias_updates=states['base'].course.count,**metrics))
    save(str(more/(n+'.csv')),rows)
    print(time.strftime('%H:%M:%S'),n,round(time.time()-t0,1),len(init),int((~ok).sum()),[round(float(r['ape']),3) for r in rows],flush=True)
if __name__=='__main__':
    stable_bias()
    todo=list(sys.argv[1:]) or list(records+fresh)
    until=time.time()+3*3600
    while todo and time.time()<until:
        for n in todo.copy():
            if (more/'stop').exists():raise SystemExit()
            if n in fresh and not (Path('frames')/n/'metadata.json').exists():continue
            if not (more/(n+'.csv')).exists():
                try:ready(n)
                except Exception:traceback.print_exc()
            todo.remove(n)
        if todo:time.sleep(30)

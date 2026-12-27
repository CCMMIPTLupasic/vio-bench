"""Paired CPU ablations. The sensor front end is frozen in all replays."""
import sys,csv,inspect,hashlib,os,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
from scipy.spatial.transform import Rotation
from matching import align,pairs
import cv2
root=Path(__file__).resolve().parent
src=root.parent/'twig-velocity-20261217'/'observer'
sys.path.insert(0,str(src))
from walkthrough import check
from tools.native_joint.streaming import PoseStream,StreamTuning
from tools.native_joint.anchor_stream import Anchor
from tools.native_joint.horizon_scale import HorizonScale
from tools.native_joint.motion_bias import fit_bias
from tools.native_joint import velocity_window as vw
lock=check()
data=root/'data'
out=root/'runs'
out.mkdir(exist_ok=True)
routes='m3ed winter summer rosario park garden grass1 grass2 rough sand ponds city'.split()
labels=dict(zip(routes,csv.DictReader((src/'results.csv').open())))
cases='B0 T1 T2 W1 W2 W3 C1 C2 C3 G1 G2'.split()
def read(n):
    if n in routes[:6]:
        with np.load(data/'records'/(n+'.npz')) as z:
            a={k:z[k] for k in ('T','K','gt','lever','rates','stamps','acc')}
            a.update({k[5:]:z[k] for k in z if k.startswith('main_')})
            obs=z['obs']
            a['obs']={k:obs[i:j] for k,i,j in zip(z['keys'],z['cuts'][:-1],z['cuts'][1:])}
        a['live']=np.load(data/'frozen'/(n+'-main-observer.npz'))['p']
    else:
        folder=data/('capture' if n in routes[6:9] else 'extra')/n
        scene=folder/(n+'-singleobserver-capture')
        with np.load(scene/'window-input.npz') as z:a=dict(z)
        with np.load(folder/(n+'.npz')) as z:a.update(gt=z['gt'],lever=z['lever'])
        a['live']=np.loadtxt(scene/'live.txt')[:,:8]
    return a
def publish(a,y):
    anchor=Anchor()
    anchor.scale=HorizonScale()
    outrows=[]
    k=0
    for at,head in zip(a['at'],a['head']):
        while k<len(y) and y[k,0]<=at:
            anchor.update(a['native'][k],y[k])
            k+=2
        assert anchor.time==at
        outrows.append(anchor.apply(head[None])[0])
    return np.array(outrows)
def stream(a,tag):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    tuning=StreamTuning(**lock['parameters']['stream_tuning'])
    s=PoseStream(a['T'],a['K'],a['stamps'],a['rates'],a['acc'],tuning=tuning)
    updates={}
    for end,n in a['edges'][tuning.bias_warmup-1::10]:
        if n>=10:
            b=a['pairs'][:n]
            value=fit_bias(b[:,0],b[:,1:])
            updates[a['native'][end,0]]=np.zeros_like(value) if tag=='G1' else value
    s.course._observe=lambda native,image:updates.get(native[0])
    turns=[]
    original=s.course.turn.correct
    def correct(anchor,increment,up,forward):
        turns.append(s.course.turn.gain)
        return increment if tag=='G2' else original(anchor,increment,up,forward)
    s.course.turn.correct=correct
    post=[];g=[];cov=[];log=[]
    step=s.window.advance
    def capture(p,q,valid,gain,C,*,flush=False):
        post.append(p.copy());g.append([*q,float(valid)])
        if len(post)%2==0:
            cov.append(np.full((10,10),np.nan) if C is None else C.copy())
            log.append([0,gain,0])
        return step(p,q,valid,gain,C,flush=flush)
    s.window.advance=capture
    y=[]
    for i,x in enumerate(a['native']):
        if x[0]>a['at'][-1]:break
        y.extend(s.push(x,a['projected'][i],None,lambda:a['obs'][i-2].astype(float)))
    assert len(post)==len(y)==2*len(cov)+1
    a.update(post=np.array(post),gyro=np.array(g),cov=np.array(cov),log=np.array(log))
    return publish(a,np.array(y)),len(updates),int(np.count_nonzero(turns))
prior=vw._prior
def control(C,k,tag):
    P=prior(C,k)
    if C is None:return P
    if tag=='C1':P[:3,3]=0;P[3,:3]=0
    if tag=='C2':P=np.diag(np.diag(P))
    if tag=='C3':P=np.diag([13e-6]*3+[.03**2])
    return P
def pair_control(tag):
    # Derive exactly the same normal equations with a single residual block zeroed.
    code=inspect.getsource(vw._pair)
    block={'W2':'3:','W3':':3'}[tag]
    needle='    return _mul(W, J), _mv(W, target)'
    assert code.count(needle)==1
    ns=vars(vw).copy()
    exec(code.replace(needle,'    W[:, '+block+'] = 0.\n'+needle),ns)
    return ns['_pair']
def window(a,tag):
    w=vw.VelocityWindow(a['stamps'],a['acc'],observer=tag!='T1')
    y=[]
    with ExitStack() as stack:
        if tag in ['W2','W3']:stack.enter_context(patch.object(vw,'_pair',pair_control(tag)))
        if tag.startswith('C'):stack.enter_context(patch.object(vw,'_prior',lambda C,k:control(C,k,tag)))
        if tag=='T2':w.gravity.advance=lambda p,q,valid:p.copy()
        if tag=='W1':w._estimate=lambda *args:np.zeros((1,7))
        for i,(p,g) in enumerate(zip(a['post'],a['gyro'])):
            idx=(i-1)//2
            C=a['cov'][idx] if i else None
            if C is not None and np.isnan(C).all():C=None
            gain=a['log'][idx,1] if i else 1.
            y.extend(w.advance(p,g[:4],bool(g[4]),gain,C))
    assert len(y)==len(a['post'])
    return publish(a,np.array(y))
def validate(p,ref):
    assert np.isfinite(p).all()
    np.testing.assert_array_equal(p[:,0],ref[:,0])
    pos=np.max(np.linalg.norm(p[:,1:4]-ref[:,1:4],axis=1))
    angle=(Rotation.from_quat(p[:,4:8]).inv()*Rotation.from_quat(ref[:,4:8])).magnitude().max()
    assert pos<1e-6 and angle<1e-6,(pos,angle)
    return pos,angle
def norm(x):return np.linalg.norm(x,axis=1)
def rms(x):return np.sqrt(np.mean(norm(x)**2))
def score(a,p):
    assert np.isfinite(p).all() and (np.diff(p[:,0])>0).all()
    np.testing.assert_array_equal(p[:,0],a['live'][:,0])
    j,i=pairs(p[:,0],a['gt'])
    gt=a['gt'][i,1:4]
    x=p[j,1:4]+Rotation.from_quat(p[j,4:8]).apply(a['lever'])
    error=align(x,gt)-gt
    res=dict(poses=len(p),paired=len(j),ape=rms(error),p95=np.percentile(norm(error),95))
    t=p[j,0]-p[j[0],0]
    for h in (2,10):
        k=t.searchsorted(t+h)
        s=np.flatnonzero(k<len(t))
        s=s[t[k[s]]-t[s]<h+.3]
        d=gt[k[s]]-gt[s]; e=error[k[s]]-error[s]
        ok=norm(d)>.5
        v=d[ok]/norm(d[ok])[:,None]
        along=(e[ok]*v).sum(1)[:,None]*v
        res.update({f'along{h}':rms(along),f'across{h}':rms(e[ok]-along),f'n{h}':int(ok.sum())})
    return res
def run(n):
    a=read(n)
    rows=[]
    for tag in cases if n in routes[:6] else cases[:-2]:
        bias=turns=pos=angle=''
        if tag=='B0' or tag.startswith('G'):
            if n in routes[:6]:
                p,bias,turns=stream(a,tag)
                if tag=='B0':validate(window(a,tag),p)
            else:p=window(a,tag)
            if tag=='B0':pos,angle=validate(p,a['live'])
        else:p=window(a,tag)
        r=score(a,p)
        assert r['poses']==int(labels[n]['poses']) and r['paired']==int(labels[n]['paired']),(n,r)
        if tag=='B0':baseline=r['ape']
        row=dict(route=n,tag=tag,**r,delta_m=r['ape']-baseline,pct=(r['ape']/baseline-1)*100,
                 gpu_ape=float(labels[n]['observer_m']),max_m=pos,max_rad=angle,motion_updates=bias,turn_intervals=turns)
        rows.append(row)
        np.save(out/(n+'-'+tag+'.npy'),p)
        with (out/(n+'.csv')).open('w') as f:
            w=csv.DictWriter(f,row);w.writeheader();w.writerows(rows)
        print(n,tag,round(r['ape'],6),round(row['pct'],3),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs={n:pool.submit(run,n) for n in sys.argv[1:] or routes}
        failed=[]
        for n,f in jobs.items():
            try:f.result()
            except Exception:
                import traceback
                failed.append(n);traceback.print_exc()
        if failed:raise SystemExit(str(failed))

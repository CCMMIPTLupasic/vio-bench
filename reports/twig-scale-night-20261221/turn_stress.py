"""Perturb only the extra heading observation. All anchor projections stay fixed."""
from blend_safe import *
dest=Path('turn_stress');dest.mkdir(exist_ok=True)
def variant(a,gain,drift,delay):
    p=a['native'].copy();r=R.from_quat(p[:,4:]);t=p[:,0]
    inc=(r[:-1].inv()*r[1:]).as_rotvec()
    if delay:
        from scipy.spatial.transform import Slerp
        r=Slerp(t,r)(np.clip(t+delay,t[0],t[-1]))
    else:
        z=(a['stamps']>=t[0])&(a['stamps']<t[0]+1.)
        up=np.mean(a['acc'][z],axis=0);up=r[0].apply(up/np.linalg.norm(up))
        angle=np.r_[0,np.cumsum(gain*np.einsum('ij,j->i',r[:-1].apply(inc),up))]+np.deg2rad(drift)*(t-t[0])
        r=R.from_rotvec(angle[:,None]*up)*r
    p[:,4:]=r.as_quat()
    return p
# This only changes the observation consumed by the new module. The original graph
# output used to publish the pose remains bit-for-bit unchanged.
exec(inspect.getsource(trial).replace('def trial(a,','def stream_unstable(a,obs,').replace('b=Blend(*params)','b=Robust(*params);tilt=GyroTilt(speed_mps=3.)').replace("a['native']","obs").replace("a['post']","a['pre']").replace('u=b.step(p,raw','v=tilt.advance(p,g[:4],bool(g[4]),w.impulse)\n        u=b.step(v,raw'))
def tests():
    yield 'clean',0,0,0
    for s in (-1,1):
        for gain in (.001,.003,.006,.010,.030):yield 'turn',gain*s,0.,0.
        for drift in (.02,.1):yield 'bias',0.,s*drift,0.
        for delay in (.005,.02):yield 'delay',0.,0.,delay*s
def work(n):
    a=load(n);ref=a['live'];obs=None
    if n in cams:
        data=np.load('paths/'+n+'-release-extended20.npz');ref=data['p'];obs=data['targets']
    base=e.score(a,ref)['ape'];rows=[]
    for typ,gain,drift,delay in tests():
        q=variant(a,gain,drift,delay)
        for tag in ('both','wide','exp'):
            p,u=stream_unstable(a,q,modes[tag],obs)
            if typ=='clean':e.validate(p,np.load(folder_out/(n+'-'+tag+'.npz'))['p'])
            r=e.score(a,p)
            rows.append(dict(route=n,model=tag,case=typ,gain=gain,drift=drift,delay=delay,ref=base,ape=r['ape'],pct=100*(r['ape']/base-1),peak_deg=np.rad2deg(max(abs(u[:,-1]))),final_deg=np.rad2deg(u[-1,-1])))
    save(str(dest/(n+'.csv')),rows)
    print(time.strftime('%H:%M:%S'),n,[(tag,np.round(np.percentile([r['pct'] for r in rows if r['model']==tag],[0,50,100]),2)) for tag in ('both','wide','exp')],flush=True)
    return rows
if __name__=='__main__':save('turn-stress.csv',sum(map(work,('sand','park','garden','ponds','city','m3ed','summer','winter','rosario','grass1','grass2','rough')),[]))

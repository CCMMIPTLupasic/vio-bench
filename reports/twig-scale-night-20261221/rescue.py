"""Use CLAHE only to replace directions with too few correspondences."""
from tree_eval import *
import csv
dest2=Path('rescue');dest2.mkdir(exist_ok=True)
def mix(raw,alt,th):
    counts=0;rows=[]
    for a,b in zip(raw,alt):
        packet=[]
        for i,j in ((0,1),(1,0),(1,2),(2,1)):
            orig=a[(a[:,0]==i)&(a[:,1]==j)]
            cand=b[(b[:,0]==i)&(b[:,1]==j)]
            replace=len(orig)<th and len(cand)>len(orig)
            counts+=int(replace)
            packet.append(cand if replace else orig)
        rows.append(np.vstack(packet))
    return rows,counts
def solution(n,D,v,th):
    if n=='m3ed':
        def create(*args,**kw):
            s=streaming.PoseStream(*args,**kw);s.enable_stereo_guard(D['fb'],limit=.20);return s
        a=e.read(n);a['obs']={2*i:r for i,r in enumerate(v)}
        with patch.object(e,'PoseStream',create):p=e.stream(a,'B0')[0]
        if th==0:e.validate(p,np.load('paths/m3ed-extended20.npz')['p'])
        yield 'tree',0,e.score(a,p)
        return
    if n in ('sand','ponds','city'):
        a=load(n);times=a['post'][2::2,0];orig=vw.VelocityWindow.advance
        guard=ms.StereoGuard(D['fb'],limit=.20)
        def step(self,pose,*args,**kw):
            if self.scale_motion is None:self.enable_acceleration_gate(.005)
            i=np.searchsorted(times,pose[0]-1.e-7)
            if i<len(times) and abs(times[i]-pose[0])<1e-7:
                self.stereo_cue=guard.update(v[i],D['t'][2*i:2*i+3],D['stamps'],D['rates'],D['T'],D['K'])
            return orig(self,pose,*args,**kw)
        with patch.object(vw.VelocityWindow,'advance',step):p=e.window(a,'B0')
        if th==0:e.validate(p,np.load('paths/'+n+'-extended20.npz')['p'])
        yield 'votes',0,e.score(a,p)
    init,ok=initialize(D,v)
    s=stream(D);s.enable_stereo_guard(D['fb'],limit=.20)
    p=[]
    for i,x in enumerate(init):
        p.extend(s.push(x,x,pixel(n,i),lambda:v[(i-2)//2]))
    p=np.array(p)
    if th==0:e.validate(p,np.load(more/f'{n}.npz')['guard'])
    a=dict(gt=reference(n),lever=np.zeros(3),live=init)
    yield 'klt',int((~ok).sum()),e.score(a,p)
def run(n):
    D,obs=setup(n);z=np.load(dst/f'{n}-data.npz')
    enhanced=np.split(z['clahe'].astype(float),z['clahe_ends'][:-1])
    rows=[]
    for th in (0,12,20,32,64):
        v,count=mix(obs,enhanced,th)
        for tag,lost,r in solution(n,D,v,th):
            rows.append(dict(route=n,model=tag,threshold=th,changed_pct=100*count/(4*len(v)),missed=lost,**r))
        print(n,th,count,lost,round(float(r['ape']),4),flush=True)
    save(str(dest2/f'{n}.csv'),rows)
if __name__=='__main__':
    stable_bias()
    for n in ('m3ed','penno_night','hall_night',*records,'hall_day','ritten'):run(n)

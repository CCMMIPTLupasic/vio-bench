"""Separate changes to the scale votes from the rest of KLT in the CPU surrogate."""
from feature import *
import csv
dst2=Path('contrast');dst2.mkdir(exist_ok=True)
def compare(n):
    D,obs=setup(n);data=np.load(dst/f'{n}-data.npz');t=D['t'][2::2];fb=D['fb']
    rows=[]
    for k in ('initial',*modes):
        v=obs if k=='initial' else np.split(data[k].astype(float),data[k+'_ends'][:-1])
        fn=dst2/f'{n}-{k}-cues.npz'
        if fn.exists():c=np.load(fn)['cue']
        else:
            guard=metric_stereo.StereoGuard(fb,limit=.20)
            c=np.array([guard.update(r,D['t'][2*i:2*i+3],D['stamps'],D['rates'],D['T'],D['K']) for i,r in enumerate(v)])
            np.savez_compressed(fn,cue=c,t=t)
        if n in ('sand','ponds','city'):
            # Change only scale. Keep joint stepper and graph frozen.
            a=load(n);times=a['post'][2::2,0]
            orig=vw.VelocityWindow.advance
            def step(self,pose,*args,**kw):
                if self.scale_motion is None:self.enable_acceleration_gate(.005)
                i=np.searchsorted(times,pose[0]-1.e-7)
                if i<len(times) and abs(times[i]-pose[0])<1e-7:self.stereo_cue=tuple(c[i])
                return orig(self,pose,*args,**kw)
            with patch.object(vw.VelocityWindow,'advance',step):p=e.window(a,'B0')
            if k=='initial':e.validate(p,np.load('paths/'+n+'-extended20.npz')['p'])
            np.savez_compressed(dst2/f'{n}-{k}-main.npz',p=p)
            rows.append(dict(route=n,kind=k,method='votes',**e.score(a,p)))
        if k not in ('initial','clahe','low','gridseed'):continue
        # Same graph poses, unmodified CT3 group projection omitted on both branches.
        if n in ('sand','ponds','city'):
            a=load(n);init=a['native']
            for tag in ('base','guard'):
                s=stream(D)
                if tag=='guard':
                    s.enable_stereo_guard(fb,limit=.20)
                    s.stereo_guard.update=lambda *args,it=iter(c):tuple(next(it))
                path=[]
                for i,x in enumerate(init):
                    path.extend(s.push(x,x,pixel(n,i),lambda:v[(i-2)//2]))
                p=e.publish(a,np.array(path))
                np.savez_compressed(dst2/f'{n}-{k}-native-{tag}.npz',p=p)
                rows.append(dict(route=n,kind=k,method='native_'+tag,**e.score(a,p)))
        print(n,k,rows[-1]['ape'] if rows else 'ok',flush=True)
    if rows:save(str(dst2/(n+'.csv')),rows)
if __name__=='__main__':
    stable_bias()
    for n in sys.argv[1:] or records+fresh:compare(n)

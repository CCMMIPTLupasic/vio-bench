"""Enlarge the endpoint limit only under a supported stereo-scale correction."""
from bounded import *
import dataclasses
def replay_limit(a,f,bound=.20,mode='soft',paired=True):
    t=f['t'];cue=np.c_[t,get_cues(t,f,bound,.30,False),get_cues(t,f,bound,0.,False)]
    if not paired:raise ValueError
    return capped(a,cue,mode)
def capped(a,cue,mode):
    advance=inspect.getsource(vw.VelocityWindow.advance)
    revise=inspect.getsource(vw._Step.revise)
    import textwrap
    def change(src,tag):
        if tag=='advance':
            src=src.replace('self.recent.append(_Step(step1 + step2, scale))','''item = _Step(step1 + step2, scale)
        j = np.searchsorted(packet_times, row[0]-1.e-6)
        mean = float(history[-1]) if history and len(path)>=3 else 0.
        item.cap = max(.10,abs(mean))
        self.recent.append(item)''').replace('np.clip(scale, -.1, .1)','np.clip(scale, -item.cap, item.cap)')
        else:
            src=src.replace('-.1, .1','-self.cap, self.cap')
        env=dict(vars(vw),history=history,packet_times=a['post'][2::2,0])
        exec(textwrap.dedent(src),env)
        return env[tag]
    history=[]
    # Intercept the causal mean passed to the last node of each linear solve.
    import hybrid
    orig=hybrid.combine
    def remember(*args):
        x=orig(*args);history.append(x)
        return x
    with patch.object(hybrid,'combine',remember),patch.object(vw._Step,'revise',change(revise,'revise')),patch.object(vw.VelocityWindow,'advance',change(advance,'advance')):
        p,s=calc(a,cue,mode)
    return p,s
def compare_limit(n):
    a=load(n);f=dict(np.load(folder/(n+'-fit.npz')))
    rows=[]
    for bound in (.10,.15,.20,.25):
        p,s=replay_limit(a,f,bound)
        if bound==.10:e.validate(p,np.load('paths/'+n+'-mix-soft.npz')['p'])
        tag='extended'+str(int(bound*100))
        r=score(n,a,tag,p);r.update(limit=bound,exceeds10=int((abs(s[:,-1])>.10).sum()),peak=np.max(abs(s[:,-1])))
        np.savez_compressed('paths/'+n+'-'+tag+'.npz',p=p,s=s)
        rows.append(r);print(n,tag,*[round(r[k],4) for k in ('ape','change','along10','across10','exceeds10','peak')],flush=True)
    save('extended-'+n+'.csv',rows)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(compare_limit,sys.argv[1:] or routes))

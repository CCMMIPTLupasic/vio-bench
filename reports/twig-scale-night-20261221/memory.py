"""Sensitivity of the stereo evidence to rejection gaps."""
from extended import *
from metric_stereo_local import History

def keep(t,meas,tag,distance):
    g=History();clock=0.;last=-np.inf;vals=[]
    for i,(x,m) in enumerate(zip(t,meas)):
        ok=np.isfinite(m).all(1)&(m[:,1]>=1)&(m[:,2]>0.)
        good=ok[::2].any() and ok[1::2].any()
        dt=x-last;last=x
        if dt>=1.:g=History();clock=0.;dt=0.
        if tag.startswith('count'):
            n=int(tag[5:]);clock+=(10./(n-.5) if good else 0.)
        elif tag.startswith('path'):
            window=float(tag[4:]);clock+=distance[i]*10./window
        elif tag.startswith('retain'):
            retained=float(tag[6:])
            clock+=dt*(1. if good else retained)
        elif tag.startswith('floor'):
            minimum=int(tag[5:])
            if not good and len(g.items)>=minimum:
                output=vals[-1];vals.append(output);continue
            if len(g.items)>=minimum:
                time0=x-10.
                while len(g.items)>minimum and g.items[0][0]<time0:g.items.popleft()
                if good and g.items[0][0]<time0:g.items.popleft()
                if g.items and g.items[0][0]<time0:clock=g.items[0][0]+9.99
                else:clock=x
            else:clock=x
        elif tag=='base':clock=x
        else:raise ValueError(tag)
        vals.append(g.update(clock,m,.2,.30))
    return np.array(vals)
def cues(n,a,f,tag):
    t=f['t'];dt=np.diff(a['native'][:,1:4],axis=0)
    dist=np.pad(np.linalg.norm(dt,axis=1),(0,len(t)*2-len(dt))).reshape(-1,2).sum(1)
    u=keep(t,f['all'],tag,dist);v=keep(t,f['pixel6'],tag,dist)
    q=np.where(u*v>0,np.sign(u)*np.minimum(abs(u),abs(v)),0.)
    return np.column_stack((t,q))
tags=('base','count16','count32','count42','count60','path20','path40','path60','retain0.0','retain0.05','retain0.15','retain0.4')
def test_memory(n):
    rows=[];a=load(n);f=dict(np.load(folder/(n+'-fit.npz')))
    for tag in tags:
        c=cues(n,a,f,tag)
        p,s=capped(a,c,'soft')
        if tag=='base':e.validate(p,np.load('paths/'+n+'-extended20.npz')['p'])
        r=score(n,a,tag,p);rows.append(r)
        np.savez_compressed('paths/'+n+'-mem-'+tag+'.npz',p=p,s=s)
        print(n,tag,*[round(r[key],4) for key in ('ape','along10','across10')],flush=True)
    save('memory-'+n+'.csv',rows)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(test_memory,sys.argv[1:] or routes))

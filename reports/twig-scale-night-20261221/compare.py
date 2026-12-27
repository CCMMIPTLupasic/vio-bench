from inputs import *
from experiment_offset import score,save,replay,ProcessPoolExecutor
from policy import *
from dataclasses import replace
routes=['m3ed','sand','ponds','city','summer','winter','rosario']
def evaluate(n,*,early=False):
    a=load(n);ref=cams[n][1]
    if early and n in ('ponds','sand'):
        z=sequence(n);f=np.zeros((len(z),4,5));f[:,:,0]=z[:,1:]
        r=f.copy();r[:,:,0]=archived(n,variant='Rot')[:,5:]
        signals=dict(t=z[:,0],fixed=f,rot=r)
    else:signals=dict(np.load(folder/(n+'-pairs.npz')))
    cfg={'base':Policy(response=0.),'soft':Policy(mode='fixed',response=.125),'strong':Policy(mode='fixed'),'rot':Policy(),'agree':Policy(mode='agree'),'both':Policy(mode='consensus')}
    if not early:cfg.update(physical=Policy(geometry=True),secure=Policy(trust=True),physicalCI=Policy(geometry=True,trust=True),geometry20=Policy(geometry=True,trust=True,noise=.20))
    rows=[]
    for tag,c in cfg.items():
        z=trace(**signals,ref=ref,cfg=c)
        p=replay(a,z);r=score(n,a,'observer' if tag=='base' else tag,p)
        r.update(tag=tag,active_pct=100*np.mean(z[:,2]!=0.),avg_pct=100*np.mean(z[:,2]),neg_pct=100*np.mean(z[:,2]<0.))
        rows.append(r)
        if not early:np.savez_compressed('paths/'+n+'-'+tag+'.npz',p=p,z=z)
        print(n,tag,*[round(r[key],4) for key in ('ape','change','along10','across10','active_pct','avg_pct')],flush=True)
    return rows
if __name__=='__main__':
    from functools import partial
    Path('paths').mkdir(exist_ok=True)
    early=len(sys.argv)>1
    with ProcessPoolExecutor(max_workers=2) as pool:
        result=sum(pool.map(partial(evaluate,early=early),[n for n in routes if not early or n!='city']),[])
    save('early.csv' if early else 'compare.csv',result)

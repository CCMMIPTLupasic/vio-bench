from stress import adjust
from trajectory import *
from robust import Robust
from model import Model
from reference import score
def configs():
    return [('base',TurnConsensus()),('gauss',Model('gauss',1.)),('double',Model('cauchy',1.)),('clip',Robust('clip',.5)),('tanh',Robust('tanh',.5)),('mix',Robust('mixture',.25)),('shrink',Robust('shrink',1.5)),('floor',Robust('floor',.5))]
def screen(n):
    a,g,t,z=load(n);ref=dict(np.load('inputs/'+n+'-ref.npz'))
    target=np.load('inputs/'+n+'-auto.npz')['target']
    w=get_weights(t,z)
    inc=np.load('result/'+n+'-angles.npz')['base']
    rows=[]
    for gain in [0.,-.01,.01,-.005,.005]:
        other,alt=adjust(ref,inc,gain)
        vals=[]
        for tag,policy in configs():
            u,trace=poses(other,alt,policy)
            p=run(dict(a,poses=u),t,target,w)
            if gain==0. and tag=='base':validate(p,np.load('inputs/'+n+'-auto.npz')['p'])
            h=score(ref,p);vals.append(h['ape'])
            rows.append(dict(route=n,model=tag,**h,gain=gain,angle=np.rad2deg(trace[-1])))
        print(n,gain,np.round(vals,4),flush=True)
    save('result/'+n+'-screen.csv',rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save('screen.csv',sum(pool.map(screen,['sand','ponds','city']),[]))

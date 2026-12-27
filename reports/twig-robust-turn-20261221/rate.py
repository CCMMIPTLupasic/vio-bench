from stress import adjust
from trajectory import *
from robust import Robust
from model import Model
from reference import score
from continuous import Continuous
from prior import value
def configs():
    k=value()
    return [(s+'_'+m,Continuous(m,k,scope=s)) for s in ['full','lateral','turn'] for m in ['local','static']]
def screen(n):
    a,g,t,z=load(n);ref=dict(np.load('inputs/'+n+'-ref.npz'))
    target=np.load('inputs/'+n+'-auto.npz')['target']
    w=get_weights(t,z)
    inc=np.load('result/'+n+'-angles.npz')['base']
    rows=[]
    for gain in ([0.,-.01,.01] if n in ('ponds','sand') else [0.]):
        other,alt=adjust(ref,inc,gain)
        vals=[]
        for tag,policy in configs():
            u,trace=poses(other,alt,policy)
            p=run(dict(a,poses=u),t,target,w)
            if gain==0. and tag=='base':validate(p,np.load('inputs/'+n+'-auto.npz')['p'])
            h=score(ref,p);vals.append(h['ape'])
            rows.append(dict(route=n,model=tag,**h,gain=gain,angle=np.rad2deg(trace[-1])))
        print(n,gain,np.round(vals,4),flush=True)
    save('result/'+n+'-cont.csv',rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save('cont.csv',sum(pool.map(screen,['sand','ponds','city','m3ed','summer','winter','rosario']),[]))

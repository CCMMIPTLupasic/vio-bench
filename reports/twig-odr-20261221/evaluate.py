from trajectory import *
from temporal import Temporal
from summary import read
def task(n):
    a,g,t,z=load(n);ref=dict(np.load('inputs/'+n+'-ref.npz'))
    truth=dict(np.load('inputs/'+n+'-auto.npz'))
    w=get_weights(t,z)
    inc=np.load('result/'+n+'-angles.npz')['base']
    out=[];data={}
    base=metrics(n,'base',ref,truth['p'])
    for m in ['before','graph','soft']:
        for tau in [.5,1.,2.]:
            tag=m+str(tau)
            u,trace=poses(ref,inc,Temporal(m,tau))
            path=run(dict(a,poses=u),t,truth['target'],w)
            r=metrics(n,tag,ref,path)
            out.append(dict(r,relative=100*(r['ape']/base['ape']-1),angle=np.rad2deg(trace[-1])))
            data[tag]=u;data[tag+'_out']=path
    print(n,np.round([r['relative'] for r in out],3),flush=True)
    np.savez_compressed('result/'+n+'-temporal.npz',**data)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save('temporal.csv',sum(pool.map(task,ROUTES),[]))

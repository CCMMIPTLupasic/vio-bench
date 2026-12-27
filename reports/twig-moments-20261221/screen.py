from trajectory import *
from adaptive_turn import AdaptiveTurn
from state import estimate,read_obs
from reference import score
def variants(o):
    old=np.nan_to_num(o['old'])
    for name,args in [('graph',{}),('klt',dict(source='klt')),('epi',dict(source='epi')),('block',dict(block=1.)),('static',dict(diffusion=0.)),('fast',dict(diffusion=4.)),('smooth',dict(tau=1.)),('slow',dict(tau=5.))]:
        a=estimate(o,**args)
        yield name,AdaptiveTurn(a[:,1]),a
        if name in ['graph','block','smooth']:
            yield name+'_bk',AdaptiveTurn(a[:,1],a[:,0]-old),a
        if name=='graph':
            yield 'gated',AdaptiveTurn(a[:,1],a[:,0]-old,True),a
            yield 'zero',AdaptiveTurn(np.zeros(len(old))),a
def test(n):
    a,g,t,z=load(n);ref=dict(np.load('inputs/'+n+'-ref.npz'))
    target=np.load('inputs/'+n+'-auto.npz')['target']
    w=get_weights(t,z)
    inc=np.load('result/'+n+'-angles.npz')['base']
    rows=[];states={}
    for tag,policy,x in variants(read_obs(n)):
        u,trace=poses(ref,inc,policy)
        p=run(dict(a,poses=u),t,target,w)
        m=score(ref,p)
        rows.append(dict(route=n,model=tag,**m,b=np.rad2deg(x[-1,0]),k=x[-1,1]*100,angle=np.rad2deg(trace[-1])))
        states[tag]=x
    print(n,np.round([r['ape'] for r in rows],4),flush=True)
    np.savez_compressed('result/'+n+'-state.npz',**states)
    save('result/'+n+'-screen.csv',rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save('screen.csv',sum(pool.map(test,['sand','ponds','summer','city','m3ed','winter','rosario']),[]))

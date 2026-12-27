from trials_klt import *
from reset import reset

def one_route(n):
    rows=[]
    for f in (0.,.25,.5,.75):
        if f:
            w,k=reset(n,f)
            inc=np.load(OLD/f'result/{n}-angles.npz')['base'][k:]
            z=per_pair(w.b,w.ref['pre'],w.raw,inc,axes(w.ref,w.b)['comp'],w.groups,w.K,w.T)
        else:
            w=Replay(n);z=dict(np.load('signals/'+n+'.npz'))
        w.evaluate('base')
        for tag,mode in [('control','carry_control'),('klt','residual')]:
            b,a=overlay(w,z,'base',mode)
            w.evaluate(tag,b)
            if not f and tag=='klt':np.savez_compressed('checks/'+n+'.npz',logs=a,b=b,path=w.paths[tag][421])
        for r in w.results:
            ref=w.results[list(w.w).index(r['seed'])]
            assert ref['model']=='base' and r['paired']==ref['paired'] and r['poses']==ref['poses']
            rows.append(dict(r,start=f,pct=100*(r['ape']/w.expected[r['seed']]-1)))
        save('checks/'+n+'.csv',rows)
    return rows

if __name__=='__main__':
    Path('checks').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3)as pool:save('scores.csv',sum(pool.map(one_route,['sand','ponds','m3ed','city','summer','winter','rosario']),[]))

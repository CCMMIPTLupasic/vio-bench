from setup_exp import *
import inspect
def check(n,p,a):
    sc=e.score(a,p)
    count,u=independent(a,p)
    assert abs(u-sc['ape'])<1e-8 and count==sc['paired']
    return sc
def ablate(n):
    a=e.read(n);rows=[]
    orig=j.JointStepper.step
    def noop(self,packet,gyro,rows):
        return orig(self,packet,gyro,None)
    code=inspect.getsource(orig)
    assert code.count('.apply(step)*gain')==1
    import textwrap
    scope=vars(j).copy()
    exec(textwrap.dedent(code.replace('.apply(step)*gain','.apply(step)')),scope)
    for tag,fn in [('observer',orig),('no_packet',noop),('no_length',scope['step'])]:
        with patch.object(j.JointStepper,'step',fn):p,_,_=e.stream(a,'B0')
        r=check(n,p,a)
        if tag=='observer':e.validate(p,a['live']);base=r
        r.update(route=n,tag=tag,change=100*(r['ape']/base['ape']-1))
        rows.append(r);print(n,tag,r['ape'],flush=True)
        np.savez_compressed(out/(n+'-'+tag+'.npz'),p=p)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save(out/'ablation.csv',sum(pool.map(ablate,e.routes[:6]),[]))

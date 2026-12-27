from playback import *
from physics import gates,policy
import csv
def run(n,modes):
    a=load(n); c=dict(np.load(ROOT/f'cache/{n}.npz'))
    d=gates(c,a['stamps'],a['acc']); np.savez(ROOT/f'cache/{n}-models.npz',**d)
    results=[]
    for mode in modes:
        p,_=replay(n,a,policy(d,mode))
        if mode=='same':e.validate(p,np.load(OLD/f'paths/{n}-strict.npz')['p'])
        r=e.score(a,p); m,u=independent(a,p)
        assert r['paired']==m and abs(r['ape']-u)<1.e-6
        results.append(dict(route=n,model=mode,**r))
        print(n,mode,round(r['ape'],5),flush=True)
    return results
if __name__=='__main__':
    modes=['same','sign','stereo','magnitude','delay','smooth','prob','odds']
    out=[]
    for n in cams:
        out.extend(run(n,modes));save('ape.csv',out)

"""Offline specificity test. Preserve the sequence of partial and final updates within each block."""
from replay import *
from reference import pairs,align,rms
from scipy.spatial.transform import Rotation
class Playback(Adaptive):
    def __init__(self,seq):
        super().__init__()
        self.seq=iter(seq)
    def __call__(self,*args):
        self.constant=next(self.seq)
        return super().__call__(*args)

def shuffled(rec,k):
    blocks=np.split(np.arange(len(rec)),np.flatnonzero(rec[:,2])+1)
    weights=rec[:,3:5].copy()
    # Do not swap an initial shortened block or an unfinished tail.
    for size in set(map(len,blocks[1:-1])):
        idx=np.array([b for b in blocks[1:-1] if len(b)==size])
        shift=int(np.round(k*len(idx)/11))
        weights[idx]=weights[np.roll(idx,shift,0)]
    np.testing.assert_array_equal(np.sort(weights,0),np.sort(rec[:,3:5],0))
    return weights

def segments(n,m,ref,p):
    j,i=pairs(p[:,0],ref['gt'])
    gt=ref['gt'][i,1:4]
    x=p[j,1:4]+Rotation.from_quat(p[j,4:8]).apply(ref['lever'])
    t=p[j,0]-p[j[0],0]
    out=[]
    for b in range(int((t[-1]+.3)//20)):
        keep=(t>=20*b)&(t<20*(b+1))
        if np.sum(keep)<20 or np.ptp(t[keep])<18:continue
        y=gt[keep]
        out.append(dict(route=n,model=m,start=20*b,paired=int(keep.sum()),ape=rms(align(x[keep],y)-y)))
    return out

def test(n):
    a=dict(np.load('data/'+n+'.npz'))
    ref=dict(np.load('data/'+n+'-eval.npz'))
    rec=np.load('paths/'+n+'-rv.npz')['records']
    parts=[];results=[]
    for mode in ('strict','rv','matched','other','relative','r','v'):
        parts.extend(segments(n,mode,ref,np.load('paths/'+n+'-'+mode+'.npz')['p']))
    for k in range(11):
        sol=Playback(shuffled(rec,k))
        p=publish(a,replay(a,sol))
        if k==0:validate(p,np.load('paths/'+n+'-rv.npz')['p'])
        s=score(ref,p);cnt,val=independent(ref,p)
        assert abs(val-s['ape'])<1.e-7 and cnt==s['paired']
        results.append(dict(route=n,offset=k,**s))
    print(n,round(results[0]['ape'],6),np.round(np.percentile([r['ape'] for r in results[1:]],[0,50,100]),5),flush=True)
    return parts,results
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        parts,results=zip(*pool.map(test,ROUTES))
    save('segments.csv',sum(parts,[]));save('shifts.csv',sum(results,[]))

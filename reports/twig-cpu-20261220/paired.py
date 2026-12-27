"""Exploratory paired controls for the frozen December 17 snapshot."""
from pathlib import Path
import sys, csv, json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'twig-ablation-20261219'))
import experiment as e
from audit import independent
from tools.native_joint.streaming import CourseStream
dest=here/'replay'
dest.mkdir(exist_ok=True)
def write(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)

def bias(a,tag):
    first=[]
    original_fit=e.fit_bias
    advance=CourseStream.advance
    def update(u,y):
        if tag=='median':return np.median(y,axis=0)
        if not first:first.append(original_fit(u,y))
        return first[0].copy()
    def graph(s,native,projected,image):
        _,q,ok=advance(s,native,projected,image)
        return projected.copy(),q,ok
    ctx=patch.object(CourseStream,'advance',graph) if tag=='graph' else patch.object(e,'fit_bias',update)
    with ctx:
        p,_,_=e.stream(a,tag)
        return p

def run(name):
    a=e.read(name)
    early=name in e.routes[:6]
    if early:
        orig,_,_=e.stream(a,'B0')
        e.validate(orig,a['live'])
    rows=[]
    def record(tag,p,ref):
        assert np.isfinite(p).all()
        scores=e.score(a,p)
        paired,ape=independent(a,p)
        assert scores['paired']==paired and abs(scores['ape']-ape)<1e-8
        if tag==ref:
            e.validate(p,np.load(e.out/(name+'-'+tag+'.npy')))
            if tag=='B0':e.validate(p,a['live'])
        base=next((x for x in rows if x['tag']==ref),scores)
        r=dict(route=name,tag=tag,ref=ref,**scores)
        for k in ['ape','along10','across10']:
            r['pct_'+k]=100*(scores[k]/base[k]-1)
        rows.append(r)
        np.save(dest/(name+'-'+tag+'.npy'),p)
        write(dest/(name+'.csv'),rows)
        print(name,tag,'%.5f %.3f'%(ape,r['pct_ape']),flush=True)
    record('B0',e.window(a,'B0'),'B0')
    v=[]
    def save(C,k):
        P=e.control(C,k,'C2')
        if C is not None:v.append(P[3,3])
        return P
    with patch.object(e.vw,'_prior',save):
        record('C2',e.window(a,'replay'),'C2')
    v=np.asarray(v)
    assert np.isfinite(v).all() and len(v)>10
    np.save(dest/(name+'-variance.npy'),v)
    modes={'constant':np.full_like(v,np.median(np.sqrt(v))**2)}
    for seed in [11,23,47]:
        modes['shuffle'+str(seed)]=np.random.default_rng(seed).permutation(v)
    for pct in [25,50,75]:
        modes['roll'+str(pct)]=np.roll(v,len(v)*pct//100)
    for tag,values in modes.items():
        if tag!='constant':np.testing.assert_array_equal(np.sort(values),np.sort(v))
        cursor=iter(enumerate(values))
        def moved(C,k):
            P=e.control(C,k,'C2')
            if C is not None:
                i,z=next(cursor)
                assert P[3,3]==v[i]
                P[3,3]=z
            return P
        with patch.object(e.vw,'_prior',moved):
            record(tag,e.window(a,'replay'),'C2')
        assert next(cursor,None) is None
    if early:
        for tag in ['first','median','graph']:
            record(tag,bias(a,tag),'B0')
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=sum(pool.map(run,e.routes),[])
    write(here/'all.csv',rows)

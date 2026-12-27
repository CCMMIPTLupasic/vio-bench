from replay import *
from concurrent.futures import ProcessPoolExecutor
def case(n):
    a=dict(np.load('data/klt-'+n+'.npz'))
    assert np.mean(a['check']<1.e-4)>.99
    r=a['obs']
    rows=np.c_[r,a['target'],np.ones(len(r)),np.zeros((len(r),2)),np.full(len(r),float(a['fb']))]
    obs=np.split(rows,a['cut'][:-1])
    updates={a['init'][i,0]:b.copy()for i,b in enumerate(a['bias']) if i>0 and np.any(b!=a['bias'][i-1])}
    result=[]
    for mode in ('base','neighbor','paired','paired_neighbor','paired_all'):
        cv2.setRNGSeed(0)
        tuning=streaming.StreamTuning(**run_online.stream_tuning('balanced-observer'))
        state=streaming.PoseStream(a['T'],a['K'],a['stamps'],a['rates'],a['acc'],tuning=tuning)
        state.course._observe=lambda native,image:updates.get(native[0])
        out=[]
        for i,x in enumerate(a['init']):
            if i==1:state.joint.variant=mode
            out.extend(state.push(x,x,None,lambda:obs[(i-2)//2]))
        p=np.array(out)
        if mode=='base':np.testing.assert_allclose(p,a['live'],atol=1.e-6,rtol=0.)
        a['lever']=np.zeros(3)
        r=score(a,p);cnt,v=independent(a,p)
        assert cnt==r['paired']and abs(r['ape']-v)<1.e-6
        np.savez_compressed('ct/klt-'+n+'-'+mode,path=p)
        result.append(dict(route=n,model=mode,**r))
        print(n,mode,v,flush=True)
    return result
if __name__=='__main__':
    Path('ct').mkdir(exist_ok=True)
    with ProcessPoolExecutor(2)as pool:results=list(pool.map(case,sys.argv[1:] or ['long','spot_easy','spot_hard','sand','ponds','m3ed']))
    with open('klt.csv','w')as f:
        writer=csv.DictWriter(f,results[0][0]);writer.writeheader()
        for block in results:writer.writerows(block)

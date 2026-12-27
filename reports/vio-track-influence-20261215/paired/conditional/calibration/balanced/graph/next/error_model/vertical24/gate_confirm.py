"""Paired observer tests against the previously frozen post-graph estimator."""
from gate_es import *
from confirm24 import simulate,CASES
from perturb import observe,raw,cv2
from restart import run_test
def gates(a):
    z=prep(a);f=gate_inputs(a,z)
    d0=parameters('half').delta(z)
    yield 'current',a['y']
    yield 'locked',complete(a,rotate(a['post'],d0))
    for label,span in [('round',8.),('middle',6.5),('short',5.)]:
        c=replace(round_es,span=span)
        d,b=predict_es(a,z,c)
        for k in (['all','strong','mild','motion'] if label=='round' else ['mild','strong']):
            w=weights(z,k,d-d0,f,b)
            y=rotate(a['post'],d0+w[:,None]*(d-d0))
            yield label+'-'+k,complete(a,y)
def experiments(a):
    return [evaluate(a,y,k) for k,y in gates(a)]
def trial(count):
    folder=root/'observer';folder.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    for k in range(count):
        for case in CASES:
            for n in routes:
                for v in ['main','wide']:
                    path=folder/f'{case}-{v}-{k:03d}-{n}.csv'
                    if path.exists():continue
                    if time.time()>1797546900:return
                    t0=time.perf_counter()
                    a=observe(simulate(raw(n,v),n,k,case));a.update(ds=n,variant=v)
                    res=[dict(case=case,rep=k,**r) for r in experiments(a)]
                    ref=root/'confirm'/path.name
                    if ref.is_file():
                        b=read(ref)
                        np.testing.assert_allclose([r['ape'] for r in res[:2]],[float(b[i]['ape']) for i in [0,2]],atol=2.e-8,rtol=0.)
                    write(path,res)
                    print(path.name,round(time.perf_counter()-t0,2),flush=True)
    summarize('observer')
if __name__=='__main__':
    if len(sys.argv)>1:trial(int(sys.argv[1]))
    else:
        run_test(['cold','warm'],[45,90],5.,'observer-start',experiments)
        summarize('observer-start')

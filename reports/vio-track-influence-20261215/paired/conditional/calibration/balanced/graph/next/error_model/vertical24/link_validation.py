"""Measure incremental benefit of temporal scale coupling at fixed inputs."""
from coupling import *
import common_error
def coupled(a):
    q=quantities(a)
    for k,y in candidates(a):
        if k not in ('locked','middle-mild'):continue
        name='joint' if k=='locked' else 'observer'
        o=clipped(observations(a,y));c=Options(unc=2.)
        yield name,aggregate(y,history(a,o,c,nlag=4)[0],4)
        for src,scheme in [('packet','cauchy'),('graph','constant')]:
            h=corrected_history(a,o,c,q,source=src,sigma=.005,scheme=scheme)
            yield name+'-'+src,aggregate(y,h,4)
        if name=='observer':return
def run_pair(count):
    base=root/'link';base.mkdir(exist_ok=True)
    for k in range(0,64,64//count):
        for case in CASES:
            for n in routes:
                for v in ['main','wide']:
                    path=base/f'{case}-{v}-{k:03d}-{n}.csv'
                    if path.exists():continue
                    if time.time()>1797545800:return
                    t0=time.perf_counter()
                    a=observe(simulate(raw(n,v),n,k,case));a.update(ds=n,variant=v)
                    res=[dict(case=case,rep=k,**evaluate(a,y,tag)) for tag,y in coupled(a)]
                    ref=read(root/'confirm'/path.name)
                    np.testing.assert_allclose(res[0]['ape'],float(ref[2]['ape']),atol=2.e-8,rtol=0.)
                    dest=root/'observer'/path.name
                    if dest.is_file():
                        other=next(r for r in read(dest) if r['model']=='middle-mild')
                        np.testing.assert_allclose(res[3]['ape'],float(other['ape']),atol=2.e-8,rtol=0.)
                    write(path,res)
                    print(path.name,round(time.perf_counter()-t0,2),flush=True)
    summarize('link',base='joint')
    write('link-observer.csv',summarize('link',base='observer',save=False))
def run_whole():
    common_error.outputs=coupled
    basepath=root/'linkwhole';basepath.mkdir(exist_ok=True)
    for k in range(24):
        for v in ['main','wide']:
            for n in routes:
                a=raw(n,v);base=load(n,v)
                nominal=None
                t=a['native'][:,0]
                on=t[0]+8.+((k*7)%24+.5)/24*(t[-1]-t[0]-42.)
                for duration in [1.,4.,12.,30.]:
                    path=basepath/f'whole-{duration:g}-{v}-{n}-{k:02d}.csv'
                    if path.exists():continue
                    if time.time()>1797545800:return
                    start=time.perf_counter()
                    if nominal is None:nominal=dict(coupled(base))
                    rows=common_error.calculate(a,n,v,on,duration,'whole',.03,k,base,nominal)
                    ref=root/'coherent'/path.name
                    if ref.is_file():
                        old={r['model']:r for r in read(ref)}
                        for row in rows[::3]:
                            for key in ['ape_neg','ape_pos','sensitivity']:
                                np.testing.assert_allclose(row[key],float(old[row['model']][key]),atol=2.e-8,rtol=0.)
                    write(path,rows)
                    print(path.name,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    cv2.setNumThreads(1)
    if sys.argv[1]=='whole':run_whole()
    else:run_pair(int(sys.argv[1]))

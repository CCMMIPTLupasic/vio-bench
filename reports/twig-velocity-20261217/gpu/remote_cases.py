from common_error import *
import json,sys,time,os
cv2.setNumThreads(1)
old=json.loads((root/'finished.json').read_text())
def original(n,v):
    a=raw(n,v);base=observe(a);base.update(ds=n,variant=v)
    return a,base
def process(tag):
    folder=root/tag;folder.mkdir(exist_ok=True)
    for v in ['main','wide']:
        for n in routes:
            start=time.time()
            a,base=original(n,v)
            nom=dict(outputs(base))
            test=[evaluate(base,y,k) for k,y in nom.items()]
            print(n,v,'control',[(x['model'],round(x['ape'],6)) for x in test],flush=True)
            write(tag+'-'+v+'-'+n+'.csv',test)
            def possible(name):
                return name not in old[tag] and not (folder/name).is_file()
            def store(name,res):
                write(folder/name,res)
                if time.time()>1797546300 or (root/'stop').exists():raise SystemExit
            if tag=='observer':
                for k in range(64):
                    for case in CASES:
                        name=f'{case}-{v}-{k:03d}-{n}.csv'
                        if not possible(name):continue
                        b=observe(simulate(a,n,k,case));b.update(ds=n,variant=v)
                        store(name,[dict(case=case,rep=k,**r) for r in experiments(b)])
            elif tag=='coherent':
                t=a['native'][:,0]
                for k in range(24):
                    on=t[0]+8.+((k*7)%24+.5)/24*(t[-1]-t[0]-42.)
                    for duration in [1.,4.,12.,30.]:
                        for kind in ['whole','patch','flow']:
                            name=f'{kind}-{duration:g}-{v}-{n}-{k:02d}.csv'
                            if not possible(name):continue
                            store(name,calculate(a,n,v,on,duration,kind,.03,k,base,nom))
            elif tag=='observer-start':
                from restart import cold,warm,starts
                for mode in ('cold','warm'):
                    for duration in (45,90):
                        for k in starts(a,duration,5.):
                            name=f'{mode}-{duration}-{n}-{v}-{k}.csv'
                            if not possible(name):continue
                            b=cold(a,k,duration) if mode=='cold' else warm(base,k,duration)
                            b.update(ds=n,variant=v)
                            store(name,[dict(case=f'{mode}-{duration}',rep=k,**r) for r in experiments(b)])
            print(n,v,round(time.time()-start,1),len(list(folder.glob('*.csv'))),flush=True)
    print('FINISHED',tag,flush=True)
if __name__=='__main__':process(sys.argv[1])

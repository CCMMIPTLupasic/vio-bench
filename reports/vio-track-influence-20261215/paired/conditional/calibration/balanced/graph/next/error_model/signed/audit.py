from models import *
def one(rows,**keys):
    found=[r for r in rows if all(str(r[k])==str(v) for k,v in keys.items())]
    assert len(found)==1,keys
    return found[0]
def check():
    x=np.linspace(-.75,.75,4001)
    for k in ['signed','quad']:
        p=np.array([.002,.05,-.03])
        z=predict(p,x,k)
        np.testing.assert_allclose(solve(x,z,k),p,atol=.00002)
        d=z-p[0]-x*p[1]
        np.testing.assert_allclose(d,(-1 if k=='signed' else 1)*d[::-1],atol=1.e-14)
    summary=[]
    for n in routes:
        for v in ['main','wide']:
            r=read(f'{n}-{v}-results.csv')
            assert len(r)==(7 if n in ['rosario','m3ed'] else 8)
            assert all(np.isfinite([float(z['ape']),float(z['end'])]).all() for z in r)
            assert len(set((x['poses'],x['paired']) for x in r))==1
            base=one(read('previous.csv'),ds=n,experiment='forced',points=100 if v=='main' else 121)
            for k in ['linear','quad']:
                assert abs(float(one(r,run='forced',model=k)['ape'])-float(base[k]))<2.e-7
            assert abs(float(one(r,run='control')['ape'])-float(base['checked']))<2.e-7
            for metric in ['ape','end','p95']:
                def get(tag,key='signed'):return float(one(r,run=tag,model=key)[metric])
                summary.append(dict(ds=n,variant=v,metric=metric,checked=get('control','checked'),gated_signed=get('gated'),linear=get('forced','linear'),quad=get('forced','quad'),signed=get('forced'),transfer_signed=get('transfer') if len(r)==8 else ''))
    write('summary.csv',summary)
    print('Original controls, trajectory lengths and both sign conventions verified.')
if __name__=='__main__':check()

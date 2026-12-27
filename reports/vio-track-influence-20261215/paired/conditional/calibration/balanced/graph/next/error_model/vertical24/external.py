"""Sensitivity to alternative graph histories on the same image sequences."""
from joint_window import *
from perturb import raw,observe,cv2
def input_alt(n,v):
    a=raw(n,'main')
    path=next((root.parents[8]/'vio-balanced-20261213'/'runs'/v).glob('??'+n+'/trace.npz'))
    with np.load(path) as z:
        for key in ('K','T'):np.testing.assert_allclose(z[key],a[key],rtol=1.e-10,atol=1.e-10)
        for key in ('native','projected','edges','pairs','head','at'):a[key]=z[key]
    if not len(a['at']):
        # No head runs for these modes: score committed packet endpoints only.
        a['head']=a['native'][::2].copy()
        a['at']=a['head'][:,0].copy()
    a=observe(a);a.update(ds=n,variant=v)
    return a
def run():
    cv2.setNumThreads(1)
    rows=[]
    for v in ['recentB','recentA','wideB']:
        for n in routes:
            f=root/f'{n}-{v}-input.npz'
            if not f.exists():
                a=input_alt(n,v)
                np.savez_compressed(f,**a)
            a=load(n,v)
            np.testing.assert_allclose(publish(a,a['y']),a['p'],atol=1.e-7,rtol=0.)
            y=combined(a,metric=None)
            o=observations(a,y)
            rows.extend([evaluate(a,a['y'],'current'),evaluate(a,y,'tilt')])
            for k,c in [('linear',Options()),('squared',Options(unc=2.)),('fixed',Options(prior='fixed'))]:
                out=solve_all(a,o,c)
                rows.append(evaluate(a,apply(y,out),k))
            print(n,v,*[round(r['ape'],4) for r in rows[-5:]],flush=True)
            write('external.csv',rows)
if __name__=='__main__':run()

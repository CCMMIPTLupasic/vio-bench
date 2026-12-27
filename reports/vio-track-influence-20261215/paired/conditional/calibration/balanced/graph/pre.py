from run import *
from dynamic import factors,rotvar
def test(n):
 a=inputs(n); q=a['course']
 for tag in ('current','pre','post','pre_short','pre_wide','pre_side','pre_side_low','pre_both'):
    a['course']=q
    if tag.startswith('pre'):
        args=factors(a,q)
        rv=rotvar(args,long=(1. if tag=='pre_short' else 15.))
        a['course']=apply(q,rv)
    model=side if tag.startswith('pre_side') else jp
    noise={'cross_track_px':2.4} if tag=='pre_wide' else {'lateral':.005} if tag=='pre_side_low' else {}
    y,h=solve(a,model,**noise)
    if tag=='current':
        np.testing.assert_allclose(a['raw'],y,atol=1.e-6)
    if tag=='post' or tag=='pre_both':
        y=apply(y,rotvar(factors(a,y)))
    r=evaluate_run(a,y)
    yield dict(ds=n,variant=tag,**r)
if __name__=='__main__':
    rows=[]
    for r in test(sys.argv[1]):
        rows.append(r); print(r['ds'],r['variant'],*[round(r[k],5) for k in ('ape','settled','end','vector10')],flush=True)
        with (root/(sys.argv[1]+'-pre.csv')).open('w') as f:
            w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)

from globalref import compare
from common import *
from nav import nav
from controls import controls
from measure import reference
def experiment(n):
    a=load(n);score,measures=compare(a,n)
    def control(a,mask,ix):
        v=controls(a,mask,ix)
        return dict(klt=np.ones(len(ix)),**{k:v[k] for k in ('cross','cross_max','cross_max_edge')})
    graphs=nav(n,30,control)+nav(n,9,control)
    diag=[]
    for mode in ('slerp','bridge'):
        err=reference(a,mode)
        e=err(a['target'])
        for k in ('aff','hom','depth'):
            l=err(a[k][:,:2]);q=np.isfinite(l+e)
            diag.append(dict(route=n,mode=mode,method=k,N=q.sum(),available=len(q),klt=e[q].mean(),local=l[q].mean()))
    return measures,graphs,diag
if __name__=='__main__':
    out=[]
    for n in sys.argv[1:] or names:
        out.append(experiment(n))
        for i,k in enumerate(['global','nav','diagnosis']):save(k,[r for x in out for r in x[i]])

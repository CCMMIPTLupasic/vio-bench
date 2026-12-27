from controls import *
def case(n):
    a,init,st,w,acc,corr,meta=load(n) if n in GT else cached(n)
    k=len(init)//4;i=k*2;ix=a['cut'][k-1]
    aa=dict(a,cut=a['cut'][k:]-ix,rows=a['rows'][ix:])
    data=(aa,init[i:],st,w,acc,corr[i:],meta[ix:])
    ref=dict(live=init[i:],gt=a['gt'],lever=np.zeros(3))
    row=dict(route=n,poses=len(init)-i)
    for model,kind in [('base','px_fixed'),('shared',PROPOSED),('lower','px_full_interval_lower_affine')]:
        p,_=experiment(n,kind,data,False,fixed=0. if model=='base' else None)
        m=score(ref,p);cnt,v=independent(ref,p)
        assert abs(v-m['ape'])<1.e-6
        row[model]=v
    print(row,flush=True)
    return row
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:save('restart',list(pool.map(case,GT+TEST)))

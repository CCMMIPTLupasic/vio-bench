"""Exploratory controls after inspecting Sand and Ponds. Do not select by route."""
from evaluate import *
def alternative(n):
    a=dict(np.load('inputs/'+n+'.npz'))
    v=graph_variants(a)
    full,first=v['first']
    keep=v['fb_first'][0]
    lk=a['lk'];last=v['latest'][1]
    options=dict(klt_else_first=(full,np.where(keep[:,None],lk,first)),
                 klt_else_latest=(full,np.where(keep[:,None],lk,last)),
                 guard_klt=(v['guard'][0],np.where(keep[:,None],lk,first)))
    rows,paths=test(a,options)
    np.savez_compressed('hybrid-'+n,**paths)
    return [dict(route=n,**r)for r in rows]
if __name__=='__main__':
    rows=sum([alternative(n) for n in sys.argv[1:] or clips],[])
    for r in rows:print(r['route'],r['method'],round(r['ape'],4),round(r['sim3'],4),round(r['rpe'],4),r['iter'])
    save('alternative',rows)

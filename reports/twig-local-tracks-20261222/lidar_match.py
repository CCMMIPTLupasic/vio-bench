"""Optional extraction from previous M3ED depth patches. Never used for fitting."""
from local import *
import os
for n in names:
    root=Path(os.environ['PRE'])/'inputs'
    p=np.load('inputs/'+n+'.npz')['points']
    old=np.load(root/(n+'.npz'));patch=np.load(root/(n+'-depth.npz'))['patches']
    key=np.c_[old['meta']['source'],old['src']]
    _,ix=np.unique(key,axis=0,return_index=True)
    links={tuple(v):i for i,v in enumerate(p[:,:3])}
    keep=[j for j in ix if tuple(key[j]) in links]
    rows=np.array([links[tuple(key[j])]for j in keep])
    assert np.all(p[rows,4]==1)
    np.savez_compressed('inputs/'+n+'_lidar',ids=rows,patch=patch[keep])
    print(n,len(rows),len(ix))

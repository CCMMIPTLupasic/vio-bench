"""Simulate the native select() and generate_patches() boundary on CPU tensors."""
import torch,numpy as np
from types import SimpleNamespace
from adapter import install
from evaluate import graph_variants
def test_tensor_boundary():
    for mode in ('guard','replace'):
        a=dict(np.load('inputs/sand.npz'));m=a['meta'];targets=torch.tensor(a['coords'][:,0],dtype=torch.float32)[None]
        raw=torch.tensor(a['rho']>0,dtype=torch.float32)[:,None].repeat(1,2)
        def select(s,t,point):
            model.targets=targets;model.raw=raw
            return s,t,point,targets,raw[None]
        model=SimpleNamespace(summary={},select=select)
        slam=SimpleNamespace(n=0,M=100,S=10,joint_revision_model=model,frontend_query_valid=torch.ones((1,100),dtype=torch.bool),
            generate_patches=lambda image:(torch.ones((1,100,3,1,1))*31,None))
        install(slam,mode)
        slam.generate_patches(torch.full((3,64,64),30,dtype=torch.uint8))
        bank=slam.cycle_adapter
        for t in range(1,len(a['time'])):
            q=np.flatnonzero((m['target']==t)&(a['fb']<.5))
            ids=m['point_id'][q].astype(int)
            assert np.all(np.diff(ids)>0)
            bank.records.append((ids,a['lk'][q]))
        _,_,_,xy,w=model.select(*[torch.tensor(m[k],dtype=torch.int64)for k in ('source','target','point_id')])
        expected=graph_variants(a)['guard' if mode=='guard'else 'first'][0]
        np.testing.assert_array_equal(w[0,:,0].numpy()>0,expected)
        active=expected&(a['fb']<.5)&(mode=='replace')
        np.testing.assert_allclose(xy[0,active],a['lk'][active])
        np.testing.assert_array_equal(xy[0,~active],targets[0,~active])

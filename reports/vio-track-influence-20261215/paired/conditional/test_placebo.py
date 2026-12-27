from types import SimpleNamespace
import zipfile
import numpy as np
import torch

def test_controls_preserve_groups():
    with zipfile.ZipFile('c5.zip') as z:
        ns={}
        exec(z.read('hook.py'),ns)
    count=torch.tensor([1,2,2,1,2,2,1,2,2,1,2,2])
    ii=torch.tensor([0]*9+[1]*3)
    jj=torch.tensor([0,2,4,0,2,4,0,2,4,1,2,4])
    ids=torch.arange(4)
    inv=ids.repeat_interleave(3)
    C=torch.eye(2)[None]*(1+inv[:,None,None].float())
    model=SimpleNamespace(o=SimpleNamespace(valid_revision_count=count),raw=torch.ones(12,2),ii=ii,jj=jj)
    trust=ns['reliability'](model,C,ids,inv)
    for seed,shuff,both,scalar in ns['controls'](model,ids,inv,13,C,trust):
        assert (scalar[ii==jj]==1).all()
        assert (scalar[:9:3]==1).all()
        assert (scalar[1:9:3]!=trust[1:9:3]).all()
        assert (both[1:9:3]!=trust[1:9:3]).all()
        assert (scalar[1::3]==scalar[2::3]).all()
        assert (both[9:]==trust[9:]).all()
        torch.testing.assert_close(shuff[:,0,0].sort().values,C[:,0,0].sort().values)
    with zipfile.ZipFile('d3.zip') as z:
        ns={}
        exec(z.read('hook.py'),ns)
    for seed in range(2):
        assigned=ns['reassign'](model,ids,inv,trust,seed)
        assert (assigned[1::3]==assigned[2::3]).all()
        assert (assigned[1:9:3]!=trust[1:9:3]).all()
        assert (assigned[9:]==trust[9:]).all()
        torch.testing.assert_close(assigned.sort().values,trust.sort().values)

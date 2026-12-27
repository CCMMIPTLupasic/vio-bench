import torch
from types import SimpleNamespace
from strength import strength,accumulate
def test_power_and_keep():
 q=torch.tensor([1.,.98,.95,.9,.899,.1])
 torch.testing.assert_close(strength(q,'gate90'),torch.tensor([1.,1.,1.,1.,0.,0.]))
 torch.testing.assert_close(strength(q,'power4'),q**4)
 torch.testing.assert_close(strength(q,'permu16'),q**16)
 fake=SimpleNamespace(counts=torch.zeros(6,dtype=torch.double),ii=torch.tensor([1,1,1,1,2,1]),jj=torch.tensor([1,2,2,2,2,1]),raw=torch.ones(6,2),membership=torch.ones(6))
 accumulate(fake,fake,q,strength(q,'gate95'))
 torch.testing.assert_close(fake.counts,torch.tensor([3.,2.83,2.,1.,3.,2.],dtype=torch.double))

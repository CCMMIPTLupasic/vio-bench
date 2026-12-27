"""Perturb visible non-query coordinates before any downstream consumer."""
import hashlib
import json
import numpy as np


def offsets(q, start, prediction, regime, seed=20261215):
    if regime not in ('persistent','intermittent'):
        raise ValueError(regime)
    source=start+q[:,0].astype(np.int64)
    xy=np.rint(q[:,1:]*8).astype(np.int64)
    key=source*1000000000+xy[:,0]*30000+xy[:,1]
    if regime=='intermittent':
        key=key+int(prediction)*1777777777777
    # Stable across overlapping windows for the same query in persistent mode.
    h=key.astype(np.uint64)+np.uint64(seed)
    h=(h^(h>>30))*np.uint64(0xbf58476d1ce4e5b9)
    h=(h^(h>>27))*np.uint64(0x94d049bb133111eb)
    h=h^(h>>31)
    chosen=(h%4)==0
    phi=(h>>11).astype(float)*(2*np.pi/2**53)
    return 10*np.column_stack((np.cos(phi),np.sin(phi)))*chosen[:,None]


def inject(slam,regime,path):
    import torch
    digest=hashlib.sha256()
    stats=dict(packets=0,eligible=0,changed=0,regime=regime,px=10)
    def hook(net,args,kwargs,out):
        xy,visible=out
        q=kwargs['queries'][0].detach().cpu().numpy()
        start=int(slam.n)-len(slam.local_window)
        delta=offsets(q,start,int(slam.n),regime)
        active=visible[0].detach().cpu().numpy()>.5
        future=np.arange(len(active))[:,None]>q[None,:,0]
        real=np.arange(len(active))[:,None]<len(slam.local_window)
        valid=active & future & real
        error=(delta[None,:,:]*valid[:,:,None]).astype(np.float32)
        digest.update(q.tobytes());digest.update(error.tobytes())
        stats['eligible']+=int(valid.sum())
        stats['changed']+=int((np.linalg.norm(error,axis=-1)>0).sum())
        stats['packets']+=1
        stats['sha256']=digest.hexdigest()
        path.write_text(json.dumps(stats))
        return xy+torch.as_tensor(error,dtype=xy.dtype,device=xy.device)[None],visible
    slam.network.register_forward_hook(hook,with_kwargs=True)

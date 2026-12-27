"""Experimental, opt-in measurement adapter. It never mutates cached CT3 coordinates."""
import numpy as np
if __package__:
    from .gate import CycleGate,preserve_links
else:
    from gate import CycleGate,preserve_links

class ObservationBank:
    def __init__(self,width,window):
        self.M=width
        self.gate=CycleGate(window)
        self.records=[]
    def add(self,k,gray,queries,valid):
        if k!=len(self.records):raise ValueError('frame numbering changed or a frame was skipped')
        valid=np.asarray(valid,bool)
        if valid.shape!=(self.M,) or queries.shape!=(self.M,2):raise ValueError('bad source queries')
        ids,xy,err=self.gate.advance(k,gray,k*self.M+np.flatnonzero(valid),queries[valid])
        ok=err<.5
        self.records.append((ids[ok],xy[ok]))
    def adjust(self,s,t,point,xy,visible,mode):
        if mode not in ('guard','replace'):raise ValueError(mode)
        valid=visible&(s<t)
        if np.any((point[valid]//self.M)!=s[valid]) or (valid.any() and (s[valid].min()<0 or t[valid].max()>=len(self.records))):
            raise ValueError('unexpected source or target IDs')
        out=xy.copy();mask=visible.copy();passed=np.zeros(len(t),bool)
        for j in np.unique(t[valid]):
            rows=np.flatnonzero(valid&(t==j))
            ids,q=self.records[j]
            if not len(ids):continue
            u=np.searchsorted(ids,point[rows])
            ok=(u<len(ids))&(ids[u.clip(max=len(ids)-1)]==point[rows])
            passed[rows[ok]]=True
            if mode=='replace':out[rows[ok]]=q[u[ok]]
        if mode=='guard':
            mask[valid]=preserve_links(s[valid],t[valid],visible[valid],passed[valid])
        return out,mask,passed

def install(slam,mode):
    """Call after sparse_frontend.install, before the first image. No global modifications."""
    import torch
    if mode not in ('guard','replace') or slam.n or hasattr(slam,'cycle_adapter'):
        raise ValueError('install exactly once on an empty stream')
    model=slam.joint_revision_model
    original=slam.generate_patches;select=model.select
    def cpu(x):return x.detach().cpu().numpy()
    summary={'mode':mode,'frames':0,'calls':0,'last_pass':0,'last_removed':0}
    model.summary['klt_check']=summary
    def generate(image):
        k=int(slam.n)
        patches,color=original(image)
        if not hasattr(slam,'cycle_adapter'):
            slam.cycle_adapter=ObservationBank(int(slam.M),int(slam.S))
        if image.ndim!=3 or image.shape[0] not in (1,3):raise ValueError('expected CHW grayscale')
        gray=cpu(image[0])
        if gray.min()<0 or gray.max()>255 or gray.max()<=1:raise ValueError('expected unnormalized 8-bit intensities')
        slam.cycle_adapter.add(k,gray.astype(np.uint8),cpu(patches[0,:,:2,0,0]),cpu(slam.frontend_query_valid[k]))
        summary['frames']+=1
        return patches,color
    def filtered(*args,**kwargs):
        ii,jj,kk,targets,weights=select(*args,**kwargs)
        if not ii.numel():return ii,jj,kk,targets,weights
        xy,keep,passed=slam.cycle_adapter.adjust(cpu(ii),cpu(jj),cpu(kk),cpu(targets[0]),cpu(weights[0,:,0])>0,mode)
        if mode=='replace':
            model.targets=torch.as_tensor(xy,device=targets.device,dtype=targets.dtype)[None]
        else:
            model.raw=model.raw*torch.as_tensor(keep,device=weights.device)[:,None]
        summary.update(calls=summary['calls']+1,last_pass=int(passed.sum()),last_removed=int((cpu(weights[0,:,0])>0).sum()-keep.sum()))
        return ii,jj,kk,model.targets,model.raw[None]
    slam.generate_patches=generate
    model.select=filtered

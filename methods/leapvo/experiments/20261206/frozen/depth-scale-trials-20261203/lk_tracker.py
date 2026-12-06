"""Causal native-25Hz M3ED KLT observations, with no learned tracker."""
import time
import numpy as np
from native_lk import NativeLK


def install_tracker(LV,args,torch):
    from frontends import install_tracker as original
    identity=original(LV,args,torch)
    class NoTracker(torch.nn.Module):
        def forward(self,*a,**kw):raise RuntimeError('Learned tracker is disabled')
    def load(slam):slam.network=NoTracker()
    def compute(slam,video,queries):
        started=time.perf_counter()
        B,T,_,_,_=video.shape
        assert B==1
        start=int(slam.n)-len(slam.local_window)
        q=queries.detach().cpu().numpy()[0]
        source=start+q[:,0].astype(int);slots=np.arange(len(q))%slam.M
        gate=slam.lk_tracker
        observed=len(slam.local_window)
        assert start+observed-1<=gate.current and source.max()<=gate.current
        xy=np.broadcast_to(q[None,:,1:],(T,len(q),2)).copy()
        vis=np.zeros((T,len(q)),bool)
        for src in np.unique(source):
            rows=np.flatnonzero(source==src);ids=slots[rows]
            seeds=gate.seeds[int(src)][ids]
            valid=slam.frontend_query_valid[int(src),ids].detach().cpu().numpy()
            assert np.allclose(seeds[valid],q[rows,1:][valid],atol=1e-4,rtol=0)
            for t in range(T):
                # LEAP-VO pads startup video with repeats of its latest frame.
                # Repeat the observed endpoint, without reading later images.
                target=start+min(t,observed-1)
                endpoint=gate._endpoint(int(src),target)[ids] if target!=src else seeds
                good=np.isfinite(endpoint).all(1)&valid
                xy[t,rows[good]]=endpoint[good];vis[t,rows]=good
        assert np.isfinite(xy).all()
        slam.frontend_prediction_frame=int(slam.n)
        stats=slam.frontend_stats
        stats['tracker_calls']+=1
        stats['lk_s']=stats.get('lk_s',0.)+time.perf_counter()-started
        stats['lk_visible_rows']=stats.get('lk_visible_rows',0)+int(vis.sum())
        stats['lk_total_rows']=stats.get('lk_total_rows',0)+int(vis.size)
        return torch.as_tensor(xy[None],device=video.device,dtype=torch.float32),torch.as_tensor(vis[None],device=video.device,dtype=torch.float32),{}
    LV.LEAPVO.load_weights=load
    LV.LEAPVO._compute_sparse_tracks=compute
    return identity


def attach(slam,filename,stamps,intrinsics):
    gate=NativeLK(filename,stamps,intrinsics)
    original=slam.generate_patches
    def generate(image):
        patches,colors=original(image)
        frame=int(slam.n)
        middle=patches.shape[-1]//2
        xy=patches[0,:,:2,middle,middle].detach().cpu().numpy()
        valid=slam.frontend_query_valid[frame].detach().cpu().numpy()
        gate.register(frame,xy,valid)
        return patches,colors
    slam.generate_patches=generate
    slam.lk_tracker=gate
    slam.frontend_stats['native_lk_counters']=gate.stats
    return gate

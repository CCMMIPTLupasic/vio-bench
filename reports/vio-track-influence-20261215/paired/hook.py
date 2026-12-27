"""One process per experiment. Leave the calibrated image/depth and IMU path intact."""
import dataclasses
import numpy as np
import torch

def install(mode):
    from tools.native_joint import sparse_frontend, native_translation
    if mode not in ('full','groups','spread','student','ct3','l2'):
        raise ValueError(mode)
    groups=mode in ('full','groups')
    if not groups:
        native_translation.fit_groups=lambda pair,*args: (np.ones(len(pair.rho)),None,False)
    original=sparse_frontend.install
    def configure(slam):
        original(slam)
        model=slam.joint_revision_model
        assert model.packet_motion and model.sigma==1.
        buf=model.buffer
        if not groups:
            del buf.motion
            model.packet_motion=False
        canonical=buf.canonical
        def observations():
            o=canonical()
            if mode not in ('full','spread'):
                C=torch.eye(2,dtype=o.covariance_px2.dtype,device=o.indices.device)
                o=dataclasses.replace(o,covariance_px2=C.expand(len(o.indices),2,2))
            return o
        buf.canonical=observations
        if mode=='l2':
            scope=type(model).rows.__globals__
            student=scope['student_t_torch']
            def quadratic(r,d,**kw):
                if r.shape[1]==1:
                    return student(r,d,**kw)  # same depth-at-birth prior
                return .5*r.square().sum(-1),torch.ones_like(r[:,0])
            scope['student_t_torch']=quadratic
        if mode=='ct3':
            # Capture confidence alongside factor rows at insertion, before removal.
            buf.motion=buf.raw_weights.new_empty(0)
            model.packet_motion=True
            buf.motion_stats={'checked':0,'nonunit':0}
            append,remove=buf.appended,buf.removing
            def add(start,prediction):
                old=buf.motion
                del buf.motion
                append(start,prediction)
                pairs=zip(slam.kk[start:].tolist(),slam.jj[start:].tolist(),
                          slam.targets[0,start:].detach().cpu().numpy(),buf.raw_weights[start:,0].tolist())
                values=[]
                for p,f,uv,visible in pairs:
                    if not visible:
                        values.append(0.)
                        continue
                    rec=slam.track_confidence.frames.get(f,{}).get(p)
                    if rec is None or np.max(np.abs(rec[0]-uv))>.001 or not 0<=rec[1]<=1:
                        raise ValueError(f'Cannot associate CT3 row {p} {f}')
                    values.append(rec[1])
                    buf.motion_stats['checked']+=1
                    buf.motion_stats['nonunit']+=int(rec[1]<.999)
                buf.motion=torch.cat((old,old.new_tensor(values)))
            buf.appended=add
            model.summary['confidence_used']=True
        model.summary['ablation']=mode
        print('INSTALLED',mode, type(model).__module__,flush=True)
    sparse_frontend.install=configure

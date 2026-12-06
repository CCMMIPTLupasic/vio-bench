"""Conservative late-depth prototype, distinct target frames in current BA window.

No persistent frame-slot IDs and no counting repeated BA calls as evidence.
Pose uncertainty is not calibrated here: this is a gated ablation, not a fully
probabilistic depth filter. A coherent error in poses/depth may still pass.
"""
import numpy as np

def filter_rows(point,dst,accepted,with_birth,observed_rho,precision,predicted_rho,
                source_rho,rotation_z,translation_z):
    out=accepted&with_birth
    with np.errstate(divide='ignore',invalid='ignore'):
        z=1/observed_rho
        rho=rotation_z/(z-translation_z)
        sigma=np.abs(rotation_z/(z-translation_z)**2)/(observed_rho**2*np.sqrt(precision))
        normalized=np.abs(observed_rho-predicted_rho)*np.sqrt(precision)
    candidate=(accepted&~with_birth&np.isfinite(rho)&np.isfinite(sigma)&(rho>0)&
               (sigma>0)&(sigma/rho<.2)&(normalized<3))
    admitted=0
    for pid in np.unique(point[candidate]):
        ids=np.flatnonzero(candidate&(point==pid))
        # _observations also deduplicates, but retain an explicit boundary.
        _,ix=np.unique(dst[ids],return_index=True);ids=ids[ix]
        if len(ids)<3 or np.ptp(dst[ids])<4:continue
        median=np.median(rho[ids])
        if np.max(np.abs(rho[ids]-median)/median)>.1:continue
        # A transformed measurement agreeing only with its own biased graph
        # is insufficient for certainty; this check is merely conservative.
        if np.max(np.abs(source_rho[ids]-median)/median)>.2:continue
        out[ids]=True;admitted+=1
    return out,dict(late_candidates=int(candidate.sum()),late_points_admitted=admitted,
                    late_rows_admitted=int((out&~with_birth).sum()),unique_scope='current BA window; no iteration accumulation')

def apply_gate(owner,poses,patches,intrinsics,ii,jj,kk,accepted,birth_weights,
               measurement,precision,pred):
    cpu=lambda x:x.detach().cpu().numpy()
    matrix=cpu(poses.matrix() if hasattr(poses,'matrix') else poses)[0]
    src,dst,point=map(cpu,(ii,jj,kk))
    mid=patches.shape[-1]//2;p=cpu(patches[0,kk,:,mid,mid]);K=cpu(intrinsics[0,ii])
    rotation=matrix[dst,:3,:3]@matrix[src,:3,:3].transpose(0,2,1)
    translation=matrix[dst,:3,3]-(rotation@matrix[src,:3,3,None])[...,0]
    ray=np.c_[(p[:,0]-K[:,2])/K[:,0],(p[:,1]-K[:,3])/K[:,1],np.ones(len(p))]
    az=(rotation@ray[...,None])[:,2,0]
    born=cpu(birth_weights)>0 if birth_weights is not None else np.zeros(len(point),bool)
    out,stats=filter_rows(point,dst,accepted,born,measurement,precision,cpu(pred),p[:,2],az,translation[:,2])
    owner.summary['late_depth_gate']=stats
    return out

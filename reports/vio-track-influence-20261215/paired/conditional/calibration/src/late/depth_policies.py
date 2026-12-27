"""Current-window depth policies. No GT; confidence never accumulates BA calls."""
import json
import numpy as np

POLICIES=('all','drop','late','no_residual','no_source','no_self','metric_consensus','point_budget','birth_only')

def log_birth(slam,frame,timestamp,out):
    n=int(slam.n)
    if n<=0:return
    begin=(n-1)*int(slam.M);end=n*int(slam.M)
    weights=slam.dprior_w_[begin:end].detach().cpu().numpy()
    query=slam.frontend_query_valid[n-1].detach().cpu().numpy().astype(bool)
    row=dict(frame=int(frame),timestamp_s=float(timestamp),graph_slot=n-1,valid_queries=int(query.sum()),birth_depth_points=int(((weights>0)&query).sum()),missing_birth_points=int(((weights<=0)&query).sum()))
    from pathlib import Path
    with (Path(out)/'birth_depth_history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')

def self_gate(point,dst,accepted,born,rho,precision,pred,source_rho,az,tz,policy):
    out=accepted&born
    with np.errstate(divide='ignore',invalid='ignore'):
        z=1/rho;transformed=az/(z-tz)
        sigma=np.abs(az/(z-tz)**2)/(rho*rho*np.sqrt(precision))
        normalized=np.abs(rho-pred)*np.sqrt(precision)
    valid=(accepted&~born&np.isfinite(transformed)&np.isfinite(sigma)&(transformed>0)&(sigma>0)&(sigma/transformed<.2))
    if policy not in ('no_residual','no_self'):valid&=normalized<3
    stats=dict(candidate_rows=int(valid.sum()),normalized_residual_reject=int((accepted&~born&(normalized>=3)).sum()),source_consistency_rejected_points=0)
    for pid in np.unique(point[valid]):
        ids=np.flatnonzero(valid&(point==pid));_,ix=np.unique(dst[ids],return_index=True);ids=ids[ix]
        if len(ids)<3 or np.ptp(dst[ids])<4:continue
        median=np.median(transformed[ids])
        if np.max(np.abs(transformed[ids]-median)/median)>.1:continue
        if policy not in ('no_source','no_self') and np.max(np.abs(source_rho[ids]-median)/median)>.2:
            stats['source_consistency_rejected_points']+=1;continue
        out[ids]=True
    return out,stats

def metric_consensus(point,dst,xy,rho,precision,accepted,born,rotations,intrinsics):
    """Stereo-derived 3D displacement consensus, using rotations but no BA t.

    Shared translation estimated across tracks for each frame pair. Covariance
    floors are explicit heuristics, not a sensor-calibrated probability model.
    """
    out=accepted&born;support=np.zeros(len(point),bool)
    with np.errstate(divide='ignore',invalid='ignore'):
        relative=1/(rho*np.sqrt(precision))
    valid=accepted&np.isfinite(relative)&(relative<.2)&(rho>0)
    ids=np.flatnonzero(valid);frames=np.unique(dst[ids]);pair_count=0;good_pairs=0
    frame_rows={}
    for f in frames:
        rows=ids[dst[ids]==f];_,unique=np.unique(point[rows],return_index=True)
        rows=rows[unique];rows=rows[np.argsort(point[rows],kind='stable')];frame_rows[int(f)]=rows
    for a in frames:
        b=int(a)+2
        if b not in frame_rows:continue
        ia,ib=frame_rows[int(a)],frame_rows[b]
        _,xa,xb=np.intersect1d(point[ia],point[ib],return_indices=True)
        ia,ib=ia[xa],ib[xb]
        if len(ia)<6:continue
        pair_count+=1
        def xyz(rows,f):
            fx,fy,cx,cy=intrinsics[int(f)]
            rays=np.c_[(xy[rows,0]-cx)/fx,(xy[rows,1]-cy)/fy,np.ones(len(rows))]
            points=rays/rho[rows,None]
            sigma=np.linalg.norm(rays,axis=1)/(rho[rows]**2*np.sqrt(precision[rows]))
            return points,sigma
        X,sa=xyz(ia,a);Y,sb=xyz(ib,b)
        R=rotations[b]@rotations[int(a)].T
        proposals=Y-X@R.T;translation=np.median(proposals,axis=0)
        # 0.5deg rotation floor +3cm metric floor; frozen before evaluation.
        sigma=np.sqrt(sa*sa+sb*sb+(np.deg2rad(.5)*np.linalg.norm(X,axis=1))**2+.03**2)
        inlier=np.linalg.norm(proposals-translation,axis=1)<3*sigma
        if inlier.sum()<6 or inlier.mean()<.5:continue
        good_pairs+=1;support[ia[inlier]]=True;support[ib[inlier]]=True
    for pid in np.unique(point[support&~born]):
        rows=np.flatnonzero(support&(point==pid)&~born)
        if len(np.unique(dst[rows]))>=3 and np.ptp(dst[rows])>=4:out[rows]=True
    return out,dict(candidate_rows=int(valid.sum()),metric_pairs_tested=pair_count,metric_pairs_accepted=good_pairs,metric_rows_supported=int(support.sum()))

def flush_history(owner):
    pending=getattr(owner,'_research_pending',None)
    if pending is None or owner.out is None:return
    owner.out.mkdir(exist_ok=True,parents=True)
    with (owner.out/'depth_gate_history.jsonl').open('a') as f:f.write(json.dumps(pending)+'\n')
    snapshot=getattr(owner,'_research_snapshot',None)
    if snapshot is not None and int(snapshot['frame'])==pending['frame']:
        path=owner.out/'depth_gate_snapshots';path.mkdir(exist_ok=True)
        np.savez_compressed(path/f'frame_{pending["frame"]:06d}.npz',**snapshot)
        owner._research_snapshot=None
    owner._research_pending=None

def apply(owner,poses,patches,intrinsics,targets,ii,jj,kk,accepted,birth_weights,rho,precision,pred,frame,policy):
    if policy not in POLICIES:raise ValueError(policy)
    tracker_frame=int(frame);frame=int(getattr(owner,'research_input_frame',frame))
    if getattr(owner,'_research_pending',None) is not None and owner._research_pending['frame']!=int(frame):flush_history(owner)
    cpu=lambda x:x.detach().cpu().numpy()
    point,dst=cpu(kk),cpu(jj);born=cpu(birth_weights)>0 if birth_weights is not None else np.zeros(len(point),bool)
    stats={};mask=accepted.copy();scale=np.ones(len(point))
    if policy=='drop':mask&=born
    elif policy in ('late','no_residual','no_source','no_self'):
        src=cpu(ii);M=cpu(poses.matrix() if hasattr(poses,'matrix') else poses)[0]
        mid=patches.shape[-1]//2;p=cpu(patches[0,kk,:,mid,mid]);K=cpu(intrinsics[0,ii])
        R=M[dst,:3,:3]@M[src,:3,:3].transpose(0,2,1)
        T=M[dst,:3,3]-(R@M[src,:3,3,None])[...,0]
        ray=np.c_[(p[:,0]-K[:,2])/K[:,0],(p[:,1]-K[:,3])/K[:,1],np.ones(len(p))]
        az=(R@ray[...,None])[:,2,0]
        mask,stats=self_gate(point,dst,accepted,born,rho,precision,cpu(pred),p[:,2],az,T[:,2],policy)
    elif policy=='metric_consensus':
        M=cpu(poses.matrix() if hasattr(poses,'matrix') else poses)[0]
        mask,stats=metric_consensus(point,dst,cpu(targets[0]),rho,precision,accepted,born,M[:,:3,:3],cpu(intrinsics[0]))
    elif policy=='point_budget':
        _,index,count=np.unique(point[mask],return_inverse=True,return_counts=True)
        scale[mask]=1/count[index]
    owner._research_precision_scale=scale
    stats.update(frame=int(frame),tracker_prediction_frame=tracker_frame,timestamp_s=getattr(owner,'research_input_timestamp',None),policy=policy,window_points=len(np.unique(point)),birth_window_points=len(np.unique(point[born])),base_available_rows=int(accepted.sum()),late_available_points=len(np.unique(point[accepted&~born])),accepted_rows=int(mask.sum()),late_accepted_rows=int((mask&~born).sum()),late_accepted_points=len(np.unique(point[mask&~born])),counts_scope='current BA window; unique target times; last BA call per input camera frame')
    owner._research_pending=stats;owner.summary['research_policy']=stats
    if int(frame) in (300,900,1500,1800) and policy in ('late','no_self','metric_consensus'):
        snapshot=dict(frame=np.array(int(frame)),point=point.copy(),dst=dst.copy(),accepted=accepted.copy(),born=born.copy(),rho=rho.copy(),precision=precision.copy(),pred=cpu(pred).copy(),xy=cpu(targets[0]).copy(),result_mask=mask.copy())
        if policy=='metric_consensus':snapshot.update(rotations=M[:,:3,:3].copy(),intrinsics=cpu(intrinsics[0]).copy())
        else:snapshot.update(source_rho=p[:,2].copy(),az=az.copy(),tz=T[:,2].copy())
        owner._research_snapshot=snapshot
    return mask

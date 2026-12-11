"""Offline cross-fit reliability: no GT or image/model inference inputs.

Current residuals are excluded from fitting, but cached frontend/seed context
can correlate observations. This is not a statistical independence certificate.
"""
import hashlib
from collections import Counter
import numpy as np
from tools.joint_heading.packet import validate,OBS
from tools.joint_heading.config import Config
from tools.joint_heading.geometry import pixel_covariance
from tools.joint_heading.solver import solve
from .multiview import predict_point,pose_tangent_covariance
from .gyro_epipolar import gyro_relative,fit_epipolar,score_epipolar
from .policy import Policy,precision_weight
from .bank import make_bank


def spatial_folds(packet,policy):
    result={}
    for row in np.flatnonzero(packet.is_query):
        cell=np.floor(packet.uv[row]/policy.spatial_cell_px).astype(int)
        key='%d/%d/%d/%d'%(policy.seed,packet.obs_frame[row],cell[0],cell[1])
        result[int(packet.point_ids[row])]=int.from_bytes(hashlib.blake2b(key.encode(),digest_size=8).digest(),'little')%policy.folds
    return result


def clean(value):
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    return value


def compute_scores(packet,cfg,policy=Policy(),*,methods=('multiview','gyro')):
    if set(methods)-{'multiview','gyro'}:raise ValueError('Unknown geometry method')
    p=packet;F=len(p.timestamps_s);M=len(p.uv)
    if F>policy.max_frames or M>policy.max_observations:raise ValueError('Geometry CPU frame/observation budget exceeded')
    folds=spatial_folds(p,policy);q2=np.ones(M);q3=np.ones(M);diagnostics=[dict(multiview=dict(available=False,reason='disabled'),gyro=dict(available=False,reason='disabled')) for _ in range(M)]
    active=np.ones(M,bool);Cs=[];queries={int(p.point_ids[i]):i for i in np.flatnonzero(p.is_query)}
    for i in range(M):
        c=p.confidence[i]
        if not p.is_query[i] and np.isfinite(c) and c<cfg.confidence_min:active[i]=False
        if p.available_after_s[i]>p.timestamps_s[-1]+1e-9:active[i]=False
        C=pixel_covariance(p.data['pixel_covariance'][i] if 'pixel_covariance' in p.data else None,c,cfg.pixel_sigma,cfg.confidence_power,cfg.confidence_mode,bool(p.is_query[i]))
        if C is None:active[i]=False;C=np.eye(2)*cfg.pixel_sigma**2
        Cs.append(C)
    Cs=np.array(Cs);fold_results={};fold_summaries=[]
    if 'multiview' in methods:
        visual_cfg=Config.from_dict(dict(cfg.as_dict(),bias_model='constant',gyro_factor='heading',visual_factor='pixel_depth'))
        for fold in range(policy.folds):
            kept={pid for pid,value in folds.items() if value!=fold and active[queries[pid]]}
            mask=np.array([int(pid) in kept for pid in p.point_ids])&active
            data={key:value[mask] if key in OBS else value for key,value in p.data.items()}
            try:
                train=validate(data,dict(p.metadata));fit=solve(train,visual_cfg,'visual');Cpose=pose_tangent_covariance(fit)
                available=bool(fit['success'] and not fit['bounds_reached'] and Cpose is not None)
                fold_summaries.append(dict(fold=fold,available=available,success=fit['success'],nfev=fit['nfev'],covariance_status=fit['covariance_status'],training_points=fit['used_points']))
                if available:fold_results[fold]=(fit['poses'],Cpose)
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:fold_summaries.append(dict(fold=fold,available=False,error=str(error)))
        for pid,fold in folds.items():
            obs=np.flatnonzero(p.point_ids==pid)
            for i in obs:
                if p.is_query[i]:reason='query'
                elif not active[i]:reason='inactive_observation'
                elif fold not in fold_results:reason='fold_pose_unavailable'
                else:
                    frame=p.obs_frame[i];past=obs[(p.obs_frame[obs]<frame)&active[obs]]
                    if len(past)<policy.min_past:reason='insufficient_past'
                    else:
                        poses,Cpose=fold_results[fold]
                        try:
                            prediction=predict_point(poses,p.intrinsics,p.obs_frame[past],p.uv[past],Cs[past],int(frame),Cpose,
                                min_past=policy.min_past,min_baseline=policy.min_baseline_m)
                            if prediction['available']:
                                sigma=float(np.sqrt(np.linalg.eigvalsh(prediction['covariance']).max()))
                                if sigma>policy.max_prediction_sigma_px:reason='prediction_too_uncertain'
                                else:
                                    error=p.uv[i]-prediction['mean'];chi=float(error@np.linalg.solve(prediction['covariance']+Cs[i],error))
                                    q2[i]=precision_weight(chi,policy);diagnostics[i]['multiview']=clean(dict(available=True,reason=prediction['reason'],mean=prediction['mean'],sigma_px=sigma,chi2=chi,history=len(past)));continue
                            else:reason=prediction['reason']
                        except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:reason='prediction_error: '+str(error)
                diagnostics[i]['multiview']=dict(available=False,reason=reason)
    if 'gyro' in methods:
        groups={}
        for i in range(M):
            if p.is_query[i]:diagnostics[i]['gyro']=dict(available=False,reason='query')
            elif not active[i]:diagnostics[i]['gyro']=dict(available=False,reason='inactive_observation')
        for i in np.flatnonzero(~p.is_query&active):
            query=queries[int(p.point_ids[i])]
            if not active[query]:
                diagnostics[i]['gyro']=dict(available=False,reason='inactive_query');continue
            pair=(int(p.obs_frame[query]),int(p.obs_frame[i]));groups.setdefault(pair,[]).append(i)
        for (source,target),rows in sorted(groups.items()):
            try:rotation=gyro_relative(p,cfg,source,target)
            except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:rotation=dict(available=False,reason='gyro_unavailable: '+str(error))
            for fold in range(policy.folds):
                train=np.array([i for i in rows if folds[int(p.point_ids[i])]!=fold],int);test=[i for i in rows if folds[int(p.point_ids[i])]==fold]
                if not test:continue
                if not rotation['available']:model=rotation
                elif len(train)<policy.min_other_points:model=dict(available=False,reason='insufficient_other_points')
                else:
                    query=np.array([queries[int(p.point_ids[i])] for i in train])
                    try:model=fit_epipolar(p.intrinsics,p.uv[query],p.uv[train],rotation['rotation'],rotation['covariance'],
                        pixel_sigma=cfg.pixel_sigma,source_covariances=Cs[query],target_covariances=Cs[train],point_ids=p.point_ids[train],
                        seed=policy.seed+source*65537+target*17+fold,max_trials=policy.ransac_trials,min_points=policy.min_other_points,
                        threshold=policy.ransac_threshold,min_parallax_rad=policy.min_parallax_rad)
                    except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:model=dict(available=False,reason='epipolar_error: '+str(error))
                for i in test:
                    if not model['available']:diagnostics[i]['gyro']=clean(model);continue
                    query=queries[int(p.point_ids[i])];prediction=score_epipolar(model,p.uv[query],p.uv[i],Cs[query],Cs[i])
                    if prediction['available'] and prediction['sigma_px']<=policy.max_prediction_sigma_px:
                        chi=prediction['normalized_squared_error'];q3[i]=precision_weight(chi,policy)
                        diagnostics[i]['gyro']=clean(dict(available=True,reason=prediction['reason'],chi2=chi,sigma_px=prediction['sigma_px'],line=prediction['line'],
                            correction_proposal=prediction['correction_proposal'],training_points=model['training_points'],max_gyro_time_used_s=rotation['max_gyro_time_used_s']))
                    else:diagnostics[i]['gyro']=dict(available=False,reason='epipolar_too_uncertain' if prediction['available'] else prediction['reason'])
    summary={name:dict(available=sum(d[name]['available'] for d in diagnostics),downweighted=int(np.sum(q<1)),
        reasons=dict(Counter(d[name]['reason'] for d in diagnostics))) for name,q in [('multiview',q2),('gyro',q3)]}
    metadata=dict(policy=policy.as_dict(),methods=list(methods),folds=fold_summaries,diagnostics=diagnostics,summary=summary,
        scope='offline cross-fit precision policy; cached frontend/seed context can correlate measurements; not calibrated',
        GT_inputs=False,GPU_jobs=0,image_audit_enabled=False)
    return make_bank(p,q2,q3,metadata=metadata,base_config=cfg)

"""Postflight qualification: processed acquisition frames differ from retained poses."""
import numpy as np


def qualify(stats,trajectory,iterations,planned_frames):
    if stats.get('frames')!=planned_frames:
        raise ValueError('All planned input frames must be processed')
    tr=np.asarray(trajectory,float)
    if tr.ndim!=2 or tr.shape[1]!=8 or not 3<=len(tr)<=planned_frames or not np.isfinite(tr).all():
        raise ValueError('At least three finite retained TUM poses required')
    if np.any(np.diff(tr[:,0])<=0) or not np.allclose(np.linalg.norm(tr[:,4:8],axis=1),1.,atol=1e-5,rtol=0):
        raise ValueError('Increasing times and unit pose quaternions required')
    summary=stats.get('gyro_bias_ba') or {};bias=np.asarray(summary.get('latest_bias'),float)
    if summary.get('bias_estimated') is not True or bias.shape!=(3,) or not np.isfinite(bias).all():
        raise ValueError('Actual finite jointly estimated bias required')
    if not iterations or summary.get('steps')!=len(iterations):
        raise ValueError('Complete joint iteration log required')
    accepted=0;previous=-np.inf
    for row in iterations:
        values=np.asarray([row['time_s'],row['max_gyro_time_used_s'],row['step_scale'],row['energy_before'],row['energy_after']],float)
        b=np.asarray(row['latest_bias'],float)
        if not np.isfinite(values).all() or b.shape!=(3,) or not np.isfinite(b).all():
            raise ValueError('Finite joint iterations required')
        timestamp,latest,alpha,before,after=values
        if latest>timestamp+1e-9:raise ValueError('Future gyro used')
        if timestamp<previous or timestamp>tr[-1,0]+1e-6 or not 0<=alpha<=1:
            raise ValueError('Invalid joint timing or step')
        if after>before+1e-10*max(1.,abs(before)):
            raise ValueError('Accepted objective increased')
        previous=timestamp;accepted+=int(alpha>0)
    if not accepted:raise ValueError('At least one accepted joint step required')
    if not np.array_equal(bias,np.asarray(iterations[-1]['latest_bias'],float)):
        raise ValueError('Final bias does not match joint iteration log')
    return dict(qualified=True,processed_frames=planned_frames,retained_poses=len(tr),
                trajectory_scope='end-of-run retained poses, not as-emitted online estimates',
                clip_s=float(tr[-1,0]-tr[0,0]),joint_steps=len(iterations),accepted_joint_steps=accepted,
                latest_bias=bias.tolist(),future_gyro_used=False)

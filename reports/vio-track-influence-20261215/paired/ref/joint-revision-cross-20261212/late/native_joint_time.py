"""Map native pose-buffer rows to actual acquisition times, including removals."""
import numpy as np


def retained_camera_times(slam,count):
    if type(count) is not int or count<1:raise ValueError('Positive retained pose count required')
    values=slam.tstamps_[:count]
    if hasattr(values,'detach'):values=values.detach().cpu().numpy()
    ids=np.asarray(values)
    times=np.asarray(slam.tlist,float)
    if ids.shape!=(count,) or ids.dtype.kind not in 'iu' or np.any(ids<0) or np.any(ids>=len(times)) or np.any(np.diff(ids)<=0):
        raise ValueError('Retained poses need unique increasing integer acquisition indices')
    if times.ndim!=1 or not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('Finite increasing acquisition seconds required')
    selected=times[ids].copy()
    if hasattr(slam,'frontend_stats'):
        state=slam.frontend_stats.setdefault('joint_gyro_timing',dict(mapping='pose row -> tstamps_ input index -> tlist seconds',calls=0,noncontiguous_mapping_seen=False))
        state.update(calls=state['calls']+1,retained_poses=count,latest_input_frame=int(ids[-1]),latest_time_s=float(selected[-1]),
            noncontiguous_mapping_seen=state['noncontiguous_mapping_seen'] or not np.array_equal(ids,np.arange(count)))
    return selected

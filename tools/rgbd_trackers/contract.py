"""Common RGB-D tracker measurements; no poses, IMU or GT in model inputs."""
import numpy as np


def validate(arrays):
    keys=('video','depth_z_m','intrinsics','queries','point_ids','timestamps_s','depth_convention','image_geometry')
    if any(k not in arrays for k in keys):raise ValueError('Missing required RGB-D input fields')
    d={k:np.asarray(arrays[k]).copy() for k in keys}
    if str(d['depth_convention'])!='optical_z_m' or str(d['image_geometry'])!='rectified_pinhole':
        raise ValueError('Inputs must declare optical_z_m and rectified_pinhole')
    video=d['video']
    if video.ndim!=4 or video.shape[-1]!=3 or video.dtype!=np.uint8:
        raise ValueError('video must be uint8 RGB [T,H,W,3]')
    T,H,W,_=video.shape
    if T<2 or min(H,W)<2:raise ValueError('Need at least two nonempty video frames')
    depth=d['depth_z_m'];q=d['queries'];ids=d['point_ids'];K=d['intrinsics'];times=d['timestamps_s']
    if depth.shape!=(T,H,W) or not np.issubdtype(depth.dtype,np.floating):
        raise ValueError('depth_z_m must be floating [T,H,W]')
    if K.shape==(3,3):K=np.broadcast_to(K,(T,3,3)).copy()
    if (K.shape!=(T,3,3) or not np.isfinite(K).all() or np.any(K[:,[0,1],[0,1]]<=0)
            or not np.allclose(K[:,2],np.array([0.,0.,1.])) or np.any(np.abs(np.linalg.det(K))<1e-12)):
        raise ValueError('Invalid pinhole intrinsics')
    d['intrinsics']=K
    if times.shape!=(T,) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError('timestamps_s must be strictly increasing')
    if (q.ndim!=2 or q.shape[1]!=3 or len(q)==0 or not np.isfinite(q).all()
            or np.any(q[:,0]!=np.floor(q[:,0])) or np.any(q[:,0]<0) or np.any(q[:,0]>=T)
            or np.any(q[:,1]<0) or np.any(q[:,1]>W-1) or np.any(q[:,2]<0) or np.any(q[:,2]>H-1)):
        raise ValueError('queries must be valid [N,(integer t,x,y)]')
    if (ids.shape!=(len(q),) or not np.issubdtype(ids.dtype,np.integer) or np.any(ids<0)
            or len(np.unique(ids))!=len(ids)):raise ValueError('point_ids must be unique nonnegative integers')
    d['depth_valid']=np.isfinite(depth)&(depth>0)
    qf=q[:,0].astype(int);qx=np.rint(q[:,1]).astype(int);qy=np.rint(q[:,2]).astype(int)
    if not d['depth_valid'][qf,qy,qx].all():raise ValueError('Every source query requires measured positive depth')
    d['query_depth_z_m']=depth[qf,qy,qx]
    return d


def model_depth(data,hole_policy):
    depth=data['depth_z_m'].copy();valid=data['depth_valid']
    if hole_policy not in ('reject','nearest'):raise ValueError('Unknown depth hole policy')
    if valid.all():return depth
    if hole_policy=='reject':raise ValueError('Depth holes require explicit nearest feature-input fill policy')
    from scipy.ndimage import distance_transform_edt
    for i,mask in enumerate(valid):
        if not mask.any():raise ValueError('Cannot fill a frame with no measured depth')
        indices=distance_transform_edt(~mask,return_distances=False,return_indices=True)
        depth[i]=depth[i][tuple(indices)]
    return depth


def pack_tracks(data,uv,z,visibility=None,confidence=None):
    uv=np.asarray(uv);z=np.asarray(z);T,H,W,_=data['video'].shape;N=len(data['queries'])
    if uv.shape!=(T,N,2) or z.shape!=(T,N):raise ValueError('Invalid model UV/Z output shape')
    geometry=np.isfinite(uv).all(-1)&np.isfinite(z)&(z>0)
    geometry&=(uv[...,0]>=0)&(uv[...,0]<=W-1)&(uv[...,1]>=0)&(uv[...,1]<=H-1)
    geometry&=np.arange(T)[:,None]>=data['queries'][None,:,0]
    homo=np.concatenate([uv,np.ones((T,N,1))],axis=-1)
    xyz=np.einsum('tij,tnj->tni',np.linalg.inv(data['intrinsics']),homo)*z[...,None]
    # Geometry validity is not a fabricated occlusion/visibility prediction.
    output=dict(uv=uv,depth_z_m=z,xyz_camera_m=xyz,geometry_valid=geometry,
                point_ids=data['point_ids'],queries=data['queries'],timestamps_s=data['timestamps_s'])
    for name,value in [('visibility',visibility),('confidence',confidence)]:
        if value is not None:
            value=np.asarray(value)
            if value.shape!=(T,N):raise ValueError('Invalid '+name+' output shape')
            output[name]=value
    safe=np.where(np.isfinite(uv),uv,0.)
    x=np.rint(np.clip(safe[...,0],0,W-1)).astype(np.int64);y=np.rint(np.clip(safe[...,1],0,H-1)).astype(np.int64)
    output['measured_depth_at_prediction']=geometry&data['depth_valid'][np.arange(T)[:,None],y,x]
    return output

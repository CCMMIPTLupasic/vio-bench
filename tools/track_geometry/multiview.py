"""Past-only point prediction conditional on poses fitted to other landmarks.

Pose uncertainty is propagated with its full correlations. This is a cut
prediction: held-out point history does not update the pose estimator. The
frozen-IRLS linear covariance is nominal, not a calibrated probability model.
"""
import numpy as np
from scipy.optimize import least_squares
from tools.joint_heading.metric_inertial import spd,right_jacobian


def skew(v):
    x,y,z=v;return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])


def project(T,K,point):
    local=T[:3,:3].T@(point-T[:3,3]);z=local[2]
    if z<=1e-5:return None,None,None
    fx,fy=K[0,0],K[1,1]
    D=np.array([[fx/z,0,-fx*local[0]/z**2],[0,fy/z,-fy*local[1]/z**2]])
    return local[:2]/z*np.array([fx,fy])+K[:2,2],D@T[:3,:3].T,np.column_stack([D@skew(local),-D@T[:3,:3].T])


def pose_tangent_covariance(result):
    """Convert solver Exp(seed_delta) chart into right-local rotations at MAP."""
    count=len(result['poses'])-1;n=6*count
    if result['covariance'] is None:return None
    G=np.eye(n)
    for k in range(count):G[6*k:6*k+3,6*k:6*k+3]=right_jacobian(result['pose_corrections'][k+1,:3])
    # Stage contractions explicitly: a three-operand unoptimized einsum is
    # quartic here, prohibitive near the configured 96-frame limit.
    intermediate=np.einsum('ij,jk->ik',G,result['covariance'][:n,:n])
    C=np.einsum('ij,kj->ik',intermediate,G)
    return .5*(C+C.T)


def predict_point(poses,K,past_frames,past_uv,past_covariances,target_frame,pose_covariance,
                  *,min_past=3,min_baseline=.03,huber=3.,max_nfev=60):
    T=np.asarray(poses,float);K=np.asarray(K,float);frames=np.asarray(past_frames)
    uv=np.asarray(past_uv,float);C=np.asarray(past_covariances,float);F=len(T);n=6*(F-1)
    if (T.shape!=(F,4,4) or K.shape!=(3,3) or frames.ndim!=1 or frames.dtype.kind not in 'iu'
        or uv.shape!=(len(frames),2) or not np.isfinite(np.r_[T.ravel(),K.ravel(),uv.ravel()]).all()
        or not 0<=target_frame<F or np.any(frames<0) or np.any(frames>=target_frame)
        or len(np.unique(frames))!=len(frames)):
        raise ValueError('Unique strictly past observations and finite camera geometry required')
    if K[0,0]<=0 or K[1,1]<=0 or not np.allclose(K,[[K[0,0],0,K[0,2]],[0,K[1,1],K[1,2]],[0,0,1]]):raise ValueError('Zero-skew pinhole required')
    spd(C,(len(frames),2,2),'past pixel covariance');Cp=spd(pose_covariance,(n,n),'pose covariance')
    if len(frames)<min_past:return dict(available=False,reason='insufficient_past')
    centers=T[frames,:3,3]
    if np.max(np.linalg.norm(centers-centers[0],axis=1))<min_baseline:return dict(available=False,reason='insufficient_baseline')
    rays=np.einsum('ij,nj->ni',np.linalg.inv(K),np.c_[uv,np.ones(len(uv))]);world=np.einsum('nij,nj->ni',T[frames,:3,:3],rays);world/=np.linalg.norm(world,axis=1)[:,None]
    perpendicular=np.eye(3)-np.einsum('ni,nj->nij',world,world);A=perpendicular.sum(0);ev=np.linalg.eigvalsh(A)
    if ev[0]<=1e-8*ev[-1]:return dict(available=False,reason='weak_triangulation')
    initial=np.linalg.solve(A,np.einsum('nij,nj->i',perpendicular,centers));W=np.linalg.inv(np.linalg.cholesky(C))
    def residual(point):
        local=np.einsum('nji,nj->ni',T[frames,:3,:3],point-centers);z=np.maximum(local[:,2],1e-5)
        predicted=local[:,:2]/z[:,None]*np.diag(K)[:2]+K[:2,2]
        return np.einsum('nij,nj->ni',W,predicted-uv).ravel()
    fit=least_squares(residual,initial,loss='huber',f_scale=huber,max_nfev=max_nfev,x_scale='jac')
    if not fit.success:return dict(available=False,reason='point_fit_budget')
    point=fit.x;Jp=[];Jposes=[]
    for i,frame in enumerate(frames):
        _,jp,jpose=project(T[frame],K,point)
        if jp is None:return dict(available=False,reason='cheirality')
        row=np.zeros((2,n))
        if frame>0:row[:,6*(frame-1):6*frame]=jpose
        Jp.append(W[i]@jp);Jposes.append(W[i]@row)
    Jp=np.vstack(Jp);Jposes=np.vstack(Jposes);r=residual(point);weight=np.ones(len(r));bad=np.abs(r)>huber;weight[bad]=np.sqrt(huber/np.abs(r[bad]))
    Jp=Jp*weight[:,None];Jposes=Jposes*weight[:,None];H=Jp.T@Jp;ev=np.linalg.eigvalsh(H)
    if ev[0]<=1e-10*ev[-1]:return dict(available=False,reason='singular_point_information')
    P=np.linalg.inv(H);sensitivity=-np.einsum('ij,kj,kl->il',P,Jp,Jposes)
    mean,jp,jpose=project(T[target_frame],K,point)
    if mean is None:return dict(available=False,reason='target_cheirality')
    B=np.zeros((2,n))
    if target_frame>0:B[:,6*(target_frame-1):6*target_frame]=jpose
    # Explicit contractions avoid false floating-point flags in macOS BLAS
    # for long, narrow arrays; do not mask genuine nonfinite covariance.
    B=B+np.einsum('ij,jk->ik',jp,sensitivity)
    covariance=np.einsum('ij,jk,lk->il',jp,P,jp)+np.einsum('ij,jk,lk->il',B,Cp,B)
    covariance=.5*(covariance+covariance.T)
    return dict(available=True,reason='past_only_conditional_prediction',mean=mean,
        covariance=spd(covariance,(2,2),'predictive covariance'),point=point,history_observations=len(frames),
        covariance_scope='cut prediction with correlated pose covariance and frozen IRLS; not calibrated')

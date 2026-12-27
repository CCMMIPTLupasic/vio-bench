"""Opt-in BA snapshots and CPU replay of the frozen visual/depth linear system.

Replay measures influence on a local update, not end-to-end trajectory accuracy.
The recorder adds synchronization/I/O: use diagnostic runs, not timing benchmarks.
"""
from pathlib import Path
import os,json
import numpy as np


def as_numpy(value):
    if hasattr(value,'detach'):
        value=value.detach().cpu().numpy()
    return np.asarray(value)


class BARecorder:
    def __init__(self,out,every):
        self.out=Path(out);self.every=every;self.revisions={}
        self.selected=set(json.loads(os.environ['VIO_AUDIT_FRAMES'])) if os.environ.get('VIO_AUDIT_FRAMES') else None

    def record(self,frame,**arrays):
        if self.selected is not None and frame not in self.selected:return
        if self.every<=0 or frame%self.every:
            return
        self.out.mkdir(parents=True,exist_ok=True)
        self.revisions[frame]=self.revisions.get(frame,0)+1
        payload={k:as_numpy(v) for k,v in arrays.items()}
        payload.update(frame=np.asarray(frame),revision=np.asarray(self.revisions[frame]))
        # Replacing the same frame keeps its last BA linearization, before the
        # final local update, rather than mixing multiple iterations as samples.
        target=self.out/f'window_{frame:06d}.npz';tmp=target.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,**payload)
        tmp.replace(target)


def normal_system(snapshot,drop_point_ids=()):
    s=snapshot
    if bool(s.get('adaptive_scale',False)):
        raise ValueError('Shared-scale snapshot requires soft_scale.replay_snapshot; visual-only replay omits correlated scale uncertainty')
    if bool(s.get('joint_imu',False)):
        raise ValueError('Visual-only replay cannot reproduce a joint IMU update; use the joint backend')
    if bool(s.get('gyro_prior',False)):
        raise ValueError('Gyro prior replay is not implemented; use mode=stereo')
    fixed=int(s['fixedp']);n=int(s['n_poses'])-fixed
    if n<1:raise ValueError('No free poses')
    point_ids=np.asarray(s['point_ids']).astype(int)
    m=len(point_ids)
    ii=np.asarray(s['ii']).astype(int)-fixed;jj=np.asarray(s['jj']).astype(int)-fixed
    kk=np.searchsorted(point_ids,np.asarray(s['kk']).astype(int))
    keep=~np.isin(np.asarray(s['kk']).astype(int),np.asarray(drop_point_ids))
    w=np.asarray(s['effective_weights'],dtype=float)*keep[:,None]
    r=np.asarray(s['residual'],dtype=float)
    Ji=np.asarray(s['Ji'],dtype=float);Jj=np.asarray(s['Jj'],dtype=float)
    Jz=np.asarray(s['Jz'],dtype=float).reshape(-1,2)
    H=np.zeros((n,n,6,6));g=np.zeros((n,6));E=np.zeros((n,m,6))
    C=np.bincount(kk,weights=np.sum(w*Jz*Jz,axis=1),minlength=m)
    z=np.bincount(kk,weights=np.sum(w*Jz*r,axis=1),minlength=m)
    for index,J in ((ii,Ji),(jj,Jj)):
        valid=(index>=0)&(index<n)
        np.add.at(g,index[valid],np.einsum('eac,ea->ec',J[valid],(w*r)[valid]))
        np.add.at(E,(index[valid],kk[valid]),np.einsum('eac,ea->ec',J[valid],(w*Jz)[valid]))
        for other,K in ((ii,Ji),(jj,Jj)):
            both=valid&(other>=0)&(other<n)
            blocks=np.einsum('eac,ea,ead->ecd',J[both],w[both],K[both])
            np.add.at(H,(index[both],other[both]),blocks)
    dw=np.asarray(s.get('depth_prior_weight',np.zeros(m)),dtype=float)
    prior=np.asarray(s.get('depth_prior',np.zeros(m)),dtype=float)
    rho=np.asarray(s['point_uvrho'],dtype=float)[:,2]
    C+=dw
    z+=dw*(prior-rho)
    damping=np.asarray(s['lmbda'],dtype=float).reshape(-1)
    C+=damping if len(damping)>1 else damping[0]
    if np.any(C<=0):raise ValueError('Invalid depth normal diagonal')
    H=H.transpose(0,2,1,3).reshape(6*n,6*n)
    E=E.transpose(0,2,1).reshape(6*n,m)
    g=g.reshape(-1)
    S=H-(E/C)@E.T
    y=g-E@(z/C)
    regularizer=float(s['ep'])+float(s.get('lm',1e-4))*np.diag(S)
    A=S+np.diag(regularizer)
    return dict(H=H,E=E,C=C,g=g,z=z,S=S,A=A,y=y,regularizer=regularizer,n=n)


def solve_system(q):
    try:
        L=np.linalg.cholesky(q['A'])
        dx=np.linalg.solve(L.T,np.linalg.solve(L,q['y']))
        failed=False
    except np.linalg.LinAlgError:
        dx=np.zeros_like(q['y']);failed=True
    dz=(q['z']-q['E'].T@dx)/q['C']
    return dict(delta_pose=dx.reshape(q['n'],6),delta_depth=dz,cholesky_failed=failed)


def replay(snapshot,drop_point_ids=()):
    return solve_system(normal_system(snapshot,drop_point_ids))


def compare_drop(snapshot,point_ids):
    base=replay(snapshot);removed=replay(snapshot,point_ids)
    diff=removed['delta_pose']-base['delta_pose']
    return dict(translation_update_change=float(np.linalg.norm(diff[:,:3])),
                rotation_update_change_rad=float(np.linalg.norm(diff[:,3:])),
                base_cholesky_failed=base['cholesky_failed'],
                drop_cholesky_failed=removed['cholesky_failed'],
                causal_scope='Frozen local linearization only; does not establish trajectory harm')


def main():
    import argparse,json
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('snapshot',type=Path)
    ap.add_argument('--drop-ids',type=Path,help='JSON list of global point ids')
    ap.add_argument('--drop-top-fraction',type=float)
    ap.add_argument('--height',type=int)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();s=np.load(a.snapshot)
    if a.drop_top_fraction is not None:
        if not a.height or not 0<a.drop_top_fraction<1:ap.error('Specify height and a fraction in (0,1)')
        ids=s['point_ids'][s['point_uvrho'][:,1]<a.height*a.drop_top_fraction]
    elif a.drop_ids:
        ids=np.asarray(json.loads(a.drop_ids.read_text()),dtype=int)
    else:ap.error('Specify a group to remove')
    result=compare_drop(s,ids)
    base=replay(s)
    if 'delta_pose_gpu' in s:
        reference=np.asarray(s['delta_pose_gpu'],dtype=float)
        result['cpu_gpu_delta_max_abs']=float(np.max(np.abs(base['delta_pose']-reference)))
        result['cpu_gpu_delta_relative_l2']=float(np.linalg.norm(base['delta_pose']-reference)/max(np.linalg.norm(reference),1e-12))
    rng=np.random.default_rng(0)
    random_ids=rng.choice(s['point_ids'],size=len(ids),replace=False)
    result['random_equal_count_control']=compare_drop(s,random_ids)
    result['dropped_point_count']=len(ids)
    result['frame']=int(s['frame'])
    a.out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

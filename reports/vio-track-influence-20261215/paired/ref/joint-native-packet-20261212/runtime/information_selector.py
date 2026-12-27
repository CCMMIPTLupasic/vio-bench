"""CPU selection using additive pose Schur blocks of individual point tracks.

The input is the current local linearization. This is a local information proxy,
not a guarantee of trajectory accuracy. A fixed gauge and normalized pose units
are mandatory; learned confidence is not interpreted as covariance here.
"""
import numpy as np


def point_schur_blocks(ii,jj,kk,point_ids,Ji,Jj,Jz,weights,n_poses,fixedp,depth_weights,damping):
    pids=np.asarray(point_ids,dtype=int);m=len(pids);n=int(n_poses)-int(fixedp)
    ii=np.asarray(ii,dtype=int)-fixedp;jj=np.asarray(jj,dtype=int)-fixedp
    k=np.searchsorted(pids,np.asarray(kk,dtype=int))
    if np.any(k>=m) or not np.array_equal(pids[k],kk):raise ValueError('Unmapped point id')
    w=np.asarray(weights,dtype=float);z=np.asarray(Jz,dtype=float).reshape(-1,2)
    if np.any(w<0) or not np.isfinite(w).all():raise ValueError('Invalid information weights')
    B=np.zeros((m,n,n,6,6));E=np.zeros((m,n,6))
    C=np.bincount(k,weights=np.sum(w*z*z,axis=1),minlength=m)+np.asarray(depth_weights,dtype=float)
    C+=np.asarray(damping,dtype=float).reshape(-1)
    if np.any(C<=0):raise ValueError('Nonpositive depth diagonal')
    for index,J in ((ii,np.asarray(Ji,dtype=float)),(jj,np.asarray(Jj,dtype=float))):
        valid=(index>=0)&(index<n)
        np.add.at(E,(k[valid],index[valid]),np.einsum('eac,ea->ec',J[valid],(w*z)[valid]))
        for other,K in ((ii,np.asarray(Ji,dtype=float)),(jj,np.asarray(Jj,dtype=float))):
            mask=valid&(other>=0)&(other<n)
            blocks=np.einsum('eac,ea,ead->ecd',J[mask],w[mask],K[mask])
            np.add.at(B,(k[mask],index[mask],other[mask]),blocks)
    B=B.transpose(0,1,3,2,4).reshape(m,6*n,6*n);E=E.reshape(m,6*n)
    B-=np.einsum('mc,md,m->mcd',E,E,1/C)
    return (B+B.transpose(0,2,1))*.5


def choose_tracks(blocks,point_ids,patches_per_frame=100,per_frame=50,mode='information',seed=0,
                  candidates_per_step=8,rotation_unit=.1):
    """Stochastic greedy max-logDet, with equal per-source-frame caps.

    Random control samples the same count per source group. Degenerate zero
    blocks do not require filler points. Prior is fixed I in normalized units.
    """
    H=np.asarray(blocks,dtype=float);ids=np.asarray(point_ids,dtype=int)
    if H.ndim!=3 or H.shape[0]!=len(ids) or H.shape[1]!=H.shape[2] or H.shape[1]%6:
        raise ValueError('Expected per-track pose information blocks')
    if not 0<per_frame<=patches_per_frame:raise ValueError('Invalid point budget')
    scale=np.tile([1.,1.,1.,rotation_unit,rotation_unit,rotation_unit],H.shape[1]//6)
    H=H*scale[None,:,None]*scale[None,None,:]
    available=np.flatnonzero(np.trace(H,axis1=1,axis2=2)>1e-8)
    groups=ids//patches_per_frame;rng=np.random.default_rng(seed)
    caps={g:min(per_frame,int(np.sum(groups[available]==g))) for g in np.unique(groups[available])}
    if mode=='random':
        chosen=np.concatenate([rng.choice(available[groups[available]==g],q,replace=False) for g,q in caps.items()]) if caps else np.array([],int)
        return ids[chosen],{'selected':len(chosen),'logdet':float(np.linalg.slogdet(np.eye(H.shape[1])+H[chosen].sum(0))[1])}
    if mode!='information':raise ValueError('Unknown selector')
    chosen=[];counts={g:0 for g in caps};F=np.eye(H.shape[1]);total=sum(caps.values())
    for _ in range(total):
        eligible=available[np.array([counts[groups[i]]<caps[groups[i]] for i in available])]
        sample=rng.choice(eligible,min(len(eligible),candidates_per_step),replace=False)
        signs,gains=np.linalg.slogdet(F[None]+H[sample])
        if np.any(signs<=0) or not np.isfinite(gains).all():raise ValueError('Nonpositive information objective')
        winner=int(sample[np.argmax(gains)]);chosen.append(winner);F+=H[winner]
        counts[groups[winner]]+=1;available=available[available!=winner]
    return ids[chosen],{'selected':len(chosen),'logdet':float(np.linalg.slogdet(F)[1])}

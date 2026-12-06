"""Diagnostic fixed-rotation window BA with analytic Schur elimination.

This is a cost-level proxy, not the CUDA estimator or its trajectory lifecycle.
"""
import json,time,hashlib,os
from pathlib import Path
import numpy as np
from run import ROOT,OUT,PACKET,COUNTS,TRACKS,triangulate


def huber(r,delta):
    a=np.abs(r);return np.where(a<=delta,.5*r*r,delta*(a-.5*delta))


def measurements(C,rho,d,jacobian=True):
    src,dst,pid=d['src'],d['dst'],d['pid'];Rs=d['R'];K=d['K'];r=rho[pid]
    relative=np.einsum('nji,njk->nik',Rs[dst],Rs[src]);a=np.einsum('nij,nj->ni',relative,d['rays'][pid])
    Rt=Rs[dst].transpose(0,2,1);X=a/r[:,None]+np.einsum('nij,nj->ni',Rt,C[src]-C[dst]);z=np.maximum(X[:,2],.05)
    pred=np.column_stack([K[0,0]*X[:,0]/z+K[0,2],K[1,1]*X[:,1]/z+K[1,2],1/z]);res=d['observed']-pred
    vw=np.asarray(d.get('visual_reliability',np.ones(len(X))));dw=np.asarray(d.get('target_reliability',np.ones(len(X))))
    W=np.ones_like(res);W[:,:2]=np.minimum(1,2/np.maximum(np.abs(res[:,:2]),1e-12))*vw[:,None];W[:,2]=d['target_weight']*np.minimum(1,3/np.maximum(np.abs(res[:,2])*np.sqrt(d['target_weight']),1e-12))*dw
    cost=float(np.sum(huber(res[:,:2],2)*vw[:,None])+np.sum(huber(res[:,2]*np.sqrt(d['target_weight']),3)*dw)+.5*np.sum(d['source_weight']*(d['source_rho']-rho)**2))
    if not jacobian:return cost,float(np.mean(X[:,2]<=.05))
    J=np.zeros((len(X),3,3));J[:,0,0]=K[0,0]/z;J[:,1,1]=K[1,1]/z
    front=X[:,2]>.05;J[front,0,2]=-K[0,0]*X[front,0]/z[front]**2;J[front,1,2]=-K[1,1]*X[front,1]/z[front]**2;J[front,2,2]=-1/z[front]**2
    D=np.einsum('nij,njk->nik',J,Rt);B=np.zeros((len(X),3,33))
    for frame in range(1,12):
        at=slice(3*(frame-1),3*frame);B[src==frame,:,at]+=D[src==frame];B[dst==frame,:,at]-=D[dst==frame]
    Z=np.einsum('nij,nj->ni',J,-a/(r*r)[:,None])
    return cost,res,W,B,Z,float(np.mean(~front))


def optimize(C,rho,d):
    C=C.copy();rho=rho.copy();lam=1e-4;trace=[];accepted=0
    for iteration in range(25):
        cost,res,W,B,Z,behind=measurements(C,rho,d);trace.append(cost)
        flat=B.reshape(-1,33);H=flat.T@(W[...,None]*B).reshape(-1,33);gp=np.einsum('nkp,nk,nk->p',B,W,res)
        E=np.zeros((len(rho),33));np.add.at(E,d['pid'],np.einsum('nkp,nk,nk->np',B,W,Z));E=E.T
        diag=np.bincount(d['pid'],np.sum(W*Z*Z,axis=1),minlength=len(rho))+d['source_weight']
        gd=np.bincount(d['pid'],np.sum(W*Z*res,axis=1),minlength=len(rho))+d['source_weight']*(d['source_rho']-rho)
        H+=np.diag(lam*np.maximum(np.diag(H),1e-8));diag+=lam*np.maximum(diag,1e-8)+1e-9
        S=H-(E/diag)@E.T;g=gp-E@(gd/diag)
        try:dc=np.linalg.solve(S,g)
        except np.linalg.LinAlgError:lam*=10;continue
        dr=(gd-E.T@dc)/diag;found=False
        for alpha in (1.,.5,.25,.125,.0625):
            nr=rho+alpha*dr
            if (nr<=1e-3).any() or (nr>=1/.3).any():continue
            nc=C.copy();nc[1:]+=alpha*dc.reshape(11,3);new_cost,new_behind=measurements(nc,nr,d,False)
            if np.isfinite(new_cost) and new_cost<=cost+1e-8 and (not d.get('strict_cheirality',False) or new_behind==0):
                C,rho=nc,nr;accepted+=1;lam=max(1e-7,lam*.5);found=True;break
        if not found:lam*=10
        elif np.max(np.abs(alpha*dc))<1e-5 and np.max(np.abs(alpha*dr))<1e-6:break
    end,behind=measurements(C,rho,d,False);assert end<=trace[0]+1e-6
    return C,rho,dict(cost_initial=trace[0],cost_final=end,cost_trace=trace,steps=accepted,behind_fraction=behind)


def build(p,g,c,count,support,prior,depth):
    key=f'w{count}_';q=p[key+'query'];born=q[:,0].astype(int);valid=p[key+'valid_query'];xy=p[key+'tracks'];mask=p[key+'visible'].copy();R=g[key+'Rwc'];C=g[key+'position'];K=p['K'];fb=float(p['fb'])
    if support=='image':
        for track in TRACKS:mask&=c[key+track+'_valid']&np.isfinite(c[key+track]).all(2)
    mask&=(np.arange(12)[:,None]>born[None,:])&valid[None,:]&np.isfinite(xy).all(2)
    points=np.flatnonzero(mask.sum(0)>=2);local={pid:i for i,pid in enumerate(points)}
    dst,pids=np.where(mask[:,points]);src=born[points[pids]]
    source_rho=p[key+'source_rho'][points].copy();sw=p[key+'source_precision'][points].copy();tw=p[key+'target_precision'][dst,points[pids]].copy();target_rho=p[key+'target_rho'][dst,points[pids]].copy()
    if depth=='raw':source_rho[sw>0]-=1.5/fb;target_rho[tw>0]-=1.5/fb
    if prior=='source':tw[:]=0
    rho=np.full(len(points),float(np.median(source_rho[sw>0])));from_DLT=0
    for m,i in enumerate(points):
        select=np.r_[born[i],np.flatnonzero(mask[:,i])];world=triangulate(xy[select,i],select,K,R,C)
        if world is not None:
            z=float((R[born[i]].T@(world-C[born[i]]))[2])
            if .3<z<100:rho[m]=1/z;from_DLT+=1
    rays=np.c_[(q[points,1:]-K[:2,2])/np.diag(K)[:2],np.ones(len(points))]
    obs=np.column_stack([xy[dst,points[pids]],target_rho]);sw=np.minimum(sw,1e6);tw=np.minimum(tw,1e6)
    d=dict(src=src,dst=dst,pid=pids,R=R,K=K,rays=rays,observed=obs,source_rho=source_rho,source_weight=sw,target_weight=tw)
    return C,rho,d,dict(points=len(points),visual_observations=len(src),source_priors=int(np.sum(sw>0)),target_priors=int(np.sum(tw>0)),DLT_initializations=from_DLT)


def check_jacobians(C,rho,d):
    cost,res,W,B,Z,_=measurements(C,rho,d);errors=[];eps=1e-6
    for idx in (0,10,20,30):
        nc=C.copy();nc[1:].reshape(-1)[idx]+=eps;mc=C.copy();mc[1:].reshape(-1)[idx]-=eps
        new=measurements(nc,rho,d)[1];minus=measurements(mc,rho,d)[1];numeric=(minus-new)/(2*eps);errors.append(float(np.max(np.abs(numeric-B[:,:,idx]))))
    for idx in range(min(3,len(rho))):
        nr=rho.copy();nr[idx]+=eps;mr=rho.copy();mr[idx]-=eps;new=measurements(C,nr,d)[1];minus=measurements(C,mr,d)[1];numeric=(minus-new)/(2*eps);analytic=Z*(d['pid']==idx)[:,None]
        errors.append(float(np.max(np.abs(numeric-analytic))))
    assert max(errors)<.05,errors
    return dict(max_absolute_J_error=max(errors),epsilon=eps,scope='Finite differences on realpacket at validposes;3predictedchannels,translation andrho')


def run():
    assert (OUT/'amendment3.json').exists();start=time.perf_counter();p=np.load(PACKET/'method-input.npz');g=np.load(PACKET/'evaluation-only.npz');c=np.load(OUT/'candidate-tracks.npz');rows=[];arrays={};check=None
    for count in COUNTS:
        for support in ('all','image'):
            for prior in ('source','both'):
                for depth in ('corrected','raw'):
                    variant=f'window_{support}_{prior}_{depth}';C,rho,d,metadata=build(p,g,c,count,support,prior,depth)
                    if check is None:check=check_jacobians(C,rho,d)
                    est,rr,info=optimize(C,rho,d);truth=C-C[0];delta=est-est[0];den=float(np.sum(truth**2));scale=float(np.sum(delta*truth)/den) if den>.01 else None
                    rows.append(dict(window=count,variant=variant,metric_gain=scale,GT_displacement_m=float(np.linalg.norm(C[-1]-C[0])),
                        position_RMSE_m=float(np.sqrt(np.mean(np.sum((delta-truth)**2,axis=1)))),**metadata,**info))
                    arrays[f'w{count}_{variant}_C']=est;arrays[f'w{count}_{variant}_rho']=rr
        print('windowproxy',count,'complete',flush=True)
    np.savez_compressed(OUT/'window-proxy-states.npz',**arrays)
    result=dict(status='done',rows=rows,Jacobian_check=check,CPU_wall_s=time.perf_counter()-start,source_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='GT-initialized fixedR CPU cost proxy,NOT actualCUDAfrontend/fulltrajectory. Changingrho/translation withsameobservations testslikelihood effect.')
    (OUT/'window-proxy.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)


if __name__=='__main__':run()

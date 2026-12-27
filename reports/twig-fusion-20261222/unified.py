"""Experimental causal heteroscedastic factors for TWIG packet and velocity window."""
import numpy as np
from unittest.mock import patch
from dataclasses import replace
from scipy.spatial.transform import Rotation
from rig import joint_packet as jp, velocity_window as vw
from base import read

def whiten(H,r,s,relative,par):
    # B B^T = (s^2 I + rel^2 p p^T)^-1
    amp=np.linalg.norm(par,axis=1)
    u=par/np.maximum(amp[:,None],1.e-14)
    delta=1/np.hypot(s,relative*amp)-1/s
    W=np.eye(2)/s[:,None,None]+delta[:,None,None]*u[:,:,None]*u[:,None,:]
    return np.einsum('nij,njk->nik',W,H),np.einsum('nij,nj->ni',W,r)

def bias_scale(course,default):
    hist=np.asarray(course.model.errors)
    if course.count==0 or len(hist)<10:return default
    rates=np.array(course.model.rates)
    # A robust uncertainty proxy for the three intercepts. Within-block observations are dependent.
    r=hist-np.median(hist,axis=0)
    mad=1.4826*np.median(abs(r),axis=0)
    groups=max(1,np.count_nonzero(np.diff(rates))+1)
    se=np.linalg.norm(mad)/np.sqrt(3*groups)
    return np.hypot(default,se)

class Unified:
    def __init__(self,model,mode):
        self.model=model
        self.mode=mode
        self.pixel=mode!='no_pixel';self.depth=mode!='no_depth'
        self.gyro=mode!='no_gyro';self.speed=mode!='no_speed'
        self.orig=vw._solve
        self.stats=[];self.last_speed=0.
        row=next(r for r in read('conditional') if r['scene']=='all'and r['model']=='both')
        self.theta=[float(row[k])for k in ('intercept','photo','fb','nu')]
    def install(self,stack):
        stack.enter_context(patch.object(jp,'_solve',self.solve))
        if self.speed:stack.enter_context(patch.object(vw,'_solve',self.velocity))
    def prepare(self,rows,extra):
        self.rows=rows;self.extra=extra
    def solve(self,packet,gyro,rows,K,T,gain,start,noise,weights=None,*,normal_out=None):
        # The selection used by JointStepper is a stable subsequence of the packet.
        lookup={row.tobytes():j for j,row in enumerate(self.rows)}
        ix=[lookup[row.tobytes()] for row in rows]
        fb,photo,_,spread,coverage,_=self.extra[ix].T
        a,b,c,nu=self.theta
        scale=np.exp(a+b*np.log1p(photo)+c*np.log1p(100*fb))
        # Match the original curvature at zero residual. The KLT scale has no finite variance.
        std=np.hypot(noise.pixel,np.sqrt(nu)*scale) if self.pixel else np.full(len(rows),noise.pixel)
        rel=spread/(2*1.281551566*np.sqrt(coverage)) if self.depth else np.zeros(len(rows))
        r,J,A,edge=jp._vision(packet,rows,K,T,gain)
        n=len(rows);H=np.zeros((n,2,10))
        H[:,:,:3]=J*(1-2*edge)[:,None,None]
        H[:,:,3:6]=J*edge[:,None,None];H[:,:,9]=A
        r=r-np.einsum('ijk,k->ij',J,start)*(edge==0)[:,None]
        R=Rotation.from_quat(packet[:,4:])
        dt=np.diff(packet[:,0]);dg=gyro[:-1].inv()*gyro[1:]
        innov=(R[:-1]*dg*R[1:].inv()).as_rotvec();innov[0]+=start
        G=np.zeros((2,3,10));G[0,:,:3]=np.eye(3);G[1,:,:3]=-np.eye(3);G[1,:,3:6]=np.eye(3)
        G[:,:,6:9]=R[:-1].as_matrix()*dt[:,None,None]
        i,j=rows[:,0].astype(int),rows[:,1].astype(int)
        ctr=packet[:,1:4]*gain+R.apply(T[:3,3])
        cam=R.as_matrix()@T[:3,:3]
        ray=np.einsum('nji,nj->ni',cam[j],(ctr[i]-ctr[j])*rows[:,6:7])
        par=ray[:,:2]*np.diag(K)[:2]-ray[:,2:]*(rows[:,4:6]-K[:2,2])
        H,r=whiten(H,r,std,rel,par)
        course=self.model.course
        slope=.03 if not course.turn.fit else float(course.turn.fit[-1])
        bg=bias_scale(course,noise.bias) if self.gyro else noise.bias
        gs=np.hypot(noise.gyro,slope*dg.magnitude()) if self.gyro else np.full(2,noise.gyro)
        assert noise.end_weight==1 and noise.camera_y_angle is None
        prior=np.diag([noise.angle**-2]*6+[bg**-2]*3+[0.])
        h=H.reshape(-1,10);g=G.reshape(-1,10)
        x=np.zeros(10)
        for _ in range(5):
            e=r+np.einsum('ijk,k->ij',H,x)
            w=min(1.,noise.max_tracks/n)/(1+np.sum(e*e,axis=1))
            if weights is not None:w*=weights
            ew=innov-np.einsum('ijk,k->ij',G,x)
            wg=1/(gs**2+np.sum(ew*ew,axis=1)/4) if self.gyro else 1/gs**2
            ht=h.T*np.repeat(w,2);gt=g.T*np.repeat(wg,3)
            normal=prior+np.einsum('ik,kj->ij',ht,h)+np.einsum('ik,kj->ij',gt,g)
            rhs=np.einsum('ik,k->i',gt,innov.ravel())-np.einsum('ik,k->i',ht,r.ravel())
            x=np.linalg.solve(normal,rhs)
        if normal_out is not None:normal_out[:]=normal
        self.stats.append([packet[-1,0],n,np.median(std),np.median(rel),bg,gs.mean(),np.mean(wg*gs**2)])
        return x
    def velocity(self,nodes,pairs,means=None):
        # Robustify only the longitudinal component of the existing velocity consistency term.
        # The width uses the preceding observed velocity. Orthogonal directions are untouched.
        obs=list(nodes);vs=np.array([node.velocity for node in obs])
        speed=np.linalg.norm(vs,axis=1)
        z=vs/np.maximum(speed[:,None],1.e-9)
        J=np.column_stack([np.zeros_like(z),-speed,z])
        base2=.02**2+(.002*speed)**2
        s2=.02**2+(.002*np.r_[speed[0],speed[:-1]])**2
        normals=np.stack([node.normal for node in obs])
        jj=J[:,:,None]*J[:,None,:]
        path=self.orig(obs,pairs,means)
        for _ in range(2):
            ev=np.sum(J*path,axis=1)
            precision=1/np.sqrt(s2*(s2+ev**2))
            new=normals+jj*(precision-1/base2)[:,None,None]
            path=self.orig([replace(n,normal=h) for n,h in zip(obs,new)],pairs,means)
        return path

"""Experimental causal TWIG heading overlay. Input at the gravity-window output, before velocity solve."""
from collections import deque
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp
from integral import AccumulatedError
from ray_fit import unit,solve
class Vertical:
    """Subtract change in chord velocity from mean integrated specific force."""
    def __init__(self):
        self.short=deque()
        self.long=deque()
        self.start=None
    def push(self,t,position,impulse,second):
        if self.start is None:self.start=t
        self.short.append((t,position.copy(),second.copy()))
        while self.short[0][0]<t-.5:self.short.popleft()
        t0,p,j=self.short[0]
        v=(second-j-position+p)/max(.001,t-t0)
        self.long.append((t,impulse.copy(),v))
        while self.long[0][0]<t-6.5:self.long.popleft()
        s,a,w=self.long[0]
        up=impulse-a if s==self.start else v-w
        return unit(up) if np.linalg.norm(up)>1.e-10 else np.array([0.,-1.,0.])
class Discrepancy:
    def __init__(self,fit,reference):
        self.c=fit['c']
        S=np.asarray(fit['mixture']['cov'])
        self.var=S[:,1,1]
        self.gain=-S[:,0,1]/self.var
        self.logs=np.log(fit['mixture']['prob'])-.5*np.log(self.var)
        self.df=reference['df'];self.sd=reference['sd']
        nodes,w=np.polynomial.legendre.leggauss(64)
        self.scales=np.tan(np.pi*(nodes+3)/8)
        self.log=np.log(.5*w)
    def advance(self,dt,diff,turn,visual):
        # radians at interface, fitted units deg and deg/s
        x=np.rad2deg(visual)
        z=(x/dt/self.sd)**2/self.df
        self.log+=-np.log(self.scales)-.5*(self.df+1)*(np.log1p(z/self.scales**2)-np.log1p(z))
        prob=np.exp(-np.logaddexp(0.,logsumexp(self.log)))
        prior=self.c*turn
        logs=self.logs-.5*np.rad2deg(visual-prior)**2/self.var
        gain=np.exp(logs-logsumexp(logs))@self.gain
        return prob*(diff+prior+gain*(visual-prior)),prob,gain
class Features:
    def __init__(self):
        self.extractor=cv2.SIFT_create(nfeatures=1200)
        self.matcher=cv2.BFMatcher(cv2.NORM_L2)
        self.previous=None
    def advance(self,gray):
        xy=np.empty((0,2));d=None
        if gray is not None:
            k,d=self.extractor.detectAndCompute(gray,None)
            if d is not None:
                xy=np.array([p.pt for p in k])
                d=np.sqrt(d/np.maximum(np.sum(d,axis=1,keepdims=True),1))
        prev=self.previous
        self.previous=(xy,d)
        if prev is None or d is None or prev[1]is None or len(d)<2:return np.empty((0,4))
        x,a=prev
        forward=self.matcher.knnMatch(a,d,k=2)
        rev=self.matcher.match(d,a)
        return np.array([[*x[u.queryIdx],*xy[u.trainIdx]]for u,v in forward if u.distance<.75*v.distance and rev[u.trainIdx].trainIdx==u.queryIdx]).reshape(-1,4)
class RateCheck:
    """Compare two priors on the intercept and slope of gyro minus input yaw rate."""
    def __init__(self,prior):
        self.center=np.array(prior["mean"])
        self.noise=prior["variance"]
        self.precision=np.linalg.inv(np.array([prior["narrow"],prior["wide"]]))
        self.logdet=np.linalg.slogdet(self.precision)[1]
        self.matrix=np.zeros((2,2))
        self.vector=np.zeros(2)
    def advance(self,dt,diff,turn):
        x=np.array([1.,np.rad2deg(turn)/dt])
        y=np.rad2deg(diff)/dt-x@self.center
        self.matrix+=np.outer(x,x)/self.noise
        self.vector+=x*y/self.noise
        info=self.precision+self.matrix
        state=np.einsum("ijk,k->ij",np.linalg.inv(info),self.vector)
        score=.5*(self.logdet-np.linalg.slogdet(info)[1]+state@self.vector)
        return np.exp(score[0]-np.logaddexp(*score))
class Heading:
    """One instance per continuous sequence. Feed original upstream samples, with no feedback."""
    def __init__(self,K,T,guarded=True,memory=True):
        self.K=K.copy()
        self.cam=Rotation.from_matrix(T[:3,:3])
        self.lever=T[:3,3].copy()
        self.vertical=Vertical()
        folder=Path(__file__).parent
        self.bias=Discrepancy(json.loads((folder/'fit.json').read_text())['far'],json.loads((folder/'ref.json').read_text())['far'])
        self.rate=RateCheck(json.loads((folder/"prior.json").read_text())) if guarded else None
        self.memory=AccumulatedError(json.loads((folder/"prior.json").read_text())) if memory else None
        self.step=-1
        self.last=None
        self.anchor=None
        self.delta=Rotation.identity()
        self.gyro=Rotation.identity()
        self.valid=True
    def advance(self,pose,pre_position,gyro_step,impulse,second,matches=None):
        """pose [t, x,y,z,qx,qy,qz,qw], IMU rotation vector in radians from preceding sample.
        Feed the two time integrals of world specific force through t, including current pose.
        Supply rectified (u0,v0,u1,v1) matches between successive 8-frame anchors.
        """
        t=pose[0];pos=pose[1:4];rot=Rotation.from_quat(pose[4:])
        self.step+=1
        if self.last is None:self.position=pos.copy()
        else:
            if t<=self.last[0]:raise ValueError("Non-increasing time")
            self.position+=self.delta.apply(pos-self.last[1:4])
            if gyro_step is None or not np.isfinite(gyro_step).all():self.valid=False
            else:self.gyro=self.gyro*Rotation.from_rotvec(gyro_step)
        self.last=pose.copy()
        u=self.vertical.push(t,pos,impulse,second)
        self.info=None
        if self.step%8==0:
            center=pos+rot.apply(self.lever)
            if self.step>=24 and self.valid:
                start,r0,old,p0,up=self.anchor
                dt=t-start
                moving=np.linalg.norm(pre_position-p0)/dt>=.5
                q=(r0*self.gyro*rot.inv()).as_quat()
                diff=(2*np.arctan2(q[:3]@up,q[3])+np.pi)%(2*np.pi)-np.pi
                turn=self.gyro.as_rotvec()@r0.inv().apply(up)
                amount=influence=0.
                if moving:
                    cam0=r0*self.cam
                    weight=self.rate.advance(dt,diff,turn) if self.rate is not None else 1.
                    if matches is not None and len(matches)>=12:
                        m=solve(matches,self.K,self.cam.inv()*self.gyro*self.cam,cam0.inv().apply(center-old),cam0.inv().apply(up))
                        if np.isfinite(m['far']):
                            amount,p,k=self.bias.advance(dt,diff,turn,m['far'])
                            amount*=weight
                            influence=p*weight
                            self.info=(p,k,amount)
                if self.memory is not None:
                    amount-=self.memory.advance(dt,turn,diff+self.bias.c*turn,influence,moving)
                self.delta=self.delta*Rotation.from_rotvec(amount*up)
            self.anchor=(t,rot,center,pre_position.copy(),u)
            self.gyro=Rotation.identity();self.valid=True
        return np.r_[t,self.position,(self.delta*rot).as_quat()]

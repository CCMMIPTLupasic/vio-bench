"""One unknown change of the common bias, marginalizing intercept and slope."""
import numpy as np
from split import Split


def posterior(history,theta,cov):
    if not len(history):return 0.,0.
    # Previous prefix posteriors, excluding the current packet.
    # Post-change likelihood expressed through the first row of the information increment.
    rows=np.asarray(history)
    precision=np.linalg.inv(cov)
    u=precision[0]-rows[:,:2]
    h=precision[0]@theta-rows[:,2]
    curvature=4.+u[:,0]-np.einsum('ij,jk,ik->i',u,cov,u)
    linear=h-np.einsum('ij,j->i',u,theta)
    assert np.min(curvature)>0
    delta=linear/curvature
    logw=.5*(np.log(4./curvature)+linear*delta)-np.log(len(history))
    top=max(0.,np.max(logw))
    w=np.exp(logw-top)
    w/=np.exp(-top)+w.sum()
    return float(w@delta),float(w.sum())


class Change(Split):
    def __init__(self,fb,width):
        super().__init__(fb,width,'all_zero')
        self.past=[]
        self.q=self.prob=0.
        self.probs=[]

    def common(self,K):
        return self.q

    def step(self,joint,packet,gyro,rows):
        before=self.updates
        self.probs.append(self.prob)
        result=super().step(joint,packet,gyro,rows)
        if self.updates>before:
            self.q,self.prob=posterior(self.past,self.theta,self.cov)
            j=np.linalg.inv(self.cov)[0]
            self.past.append([*j,j@self.theta])
        return result

    def summary(self,K):
        return dict(**super().summary(K),probs=np.asarray(self.probs),q=self.q,prob=self.prob)


def competing(history,theta,cov):
    """Compare no change, a scalar offset jump, and a nuisance profile change."""
    if not len(history):return 0.,0.,0.
    info,rhs=zip(*history)
    precision=np.linalg.inv(cov)
    W=precision-np.array(info)
    v=precision@theta-np.array(rhs)-np.einsum('nij,j->ni',W,theta)
    A=4.*np.eye(2)+W-W@cov@W
    x=v[:,0]/A[:,0,0]
    log1=.5*(np.log(4./A[:,0,0])+v[:,0]*x)
    y=np.linalg.solve(A,v[:,:,None])[:,:,0]
    log2=.5*(np.log(16./np.linalg.det(A))+np.sum(v*y,axis=1))
    top=max(0.,log1.max(),log2.max())
    w1,w2=np.exp(log1-top),np.exp(log2-top)
    den=len(history)*np.exp(-top)+w1.sum()+w2.sum()
    return float((w1@x)/den),float(w1.sum()/den),float(w2.sum()/den)


class Competing(Change):
    def __init__(self,fb,width):
        super().__init__(fb,width)
        self.nuisance=0.
        self.conflicts=[]

    def step(self,joint,packet,gyro,rows):
        before=self.updates
        self.probs.append(self.prob)
        self.conflicts.append(self.nuisance)
        result=Split.step(self,joint,packet,gyro,rows)
        if self.updates>before:
            self.q,self.prob,self.nuisance=competing(self.past,self.theta,self.cov)
            j=np.linalg.inv(self.cov)
            self.past.append((j,j@self.theta))
        return result

    def summary(self,K):
        return dict(**super().summary(K),nuisance=self.nuisance,conflicts=np.array(self.conflicts))

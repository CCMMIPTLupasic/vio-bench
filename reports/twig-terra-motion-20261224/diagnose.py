import numpy as np
from fusion import smooth
s=np.load('stream.npz')
V,t=s['visual'],s['time']
R=V[:-1].transpose(0,2,1)@V[1:]
b=np.load('banks.npy')
obs=smooth(b,R,t)
p=obs[:,:3]
D=np.load('reference.npz')
ref=np.einsum('nji,nj->ni',V[:-1],np.diff(D['archive'],axis=0))
gt=D['gt']
l=np.linalg.norm(np.diff(np.array([np.interp(t,gt[:,0],v) for v in gt[:,1:].T]).T,axis=0),axis=1)
err=np.linalg.norm(b[:,:,:3]-ref[:,None],axis=-1)
d=np.linalg.norm(p,axis=-1)-l
j=np.argmin(err,axis=1)
if __name__=="__main__":
 for mask in [l<.1,d<-.15,d<-.25,d>-.1]:
    print(mask.sum(),(err.min(1)[mask]<.06).mean(),np.quantile(b[mask,:,3].max(1),[.1,.5,.9]),np.median(ref[mask],0))
 np.set_printoptions(precision=2,suppress=True)
 for i in np.flatnonzero(d<-.23)[::9]:
    print(i,ref[i],p[i],b[i,:,2],b[i,:,3],err[i].min().round(2))

import numpy as np
from scipy.spatial.transform import Rotation
def regression(samples,prior=.03):
    # y ~ b + k*x, Gaussian slope prior, Cauchy-like reweighting
    a=np.asarray(samples,dtype=float); x=a[:,0]; y=a[:,1]
    z=np.array([np.median(y),0.])
    for _ in range(6):
        residual=y-z[0]-x*z[1]
        sd=max(.001,1.4826*np.median(np.abs(residual)))
        w=1/np.sqrt(1+(residual/(1.5*sd))**2)
        xm=w@x/w.sum();ym=w@y/w.sum()
        k=(w*(x-xm))@(y-ym)/((w*(x-xm))@(x-xm)+(sd/prior)**2)
        z=np.array([ym-k*xm,k])
    sigma=sd/np.sqrt((w*(x-xm))@(x-xm)+(sd/prior)**2)
    return z[0],z[1],sigma

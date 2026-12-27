import numpy as np
def sample_maps(rho, precision, xy):
    """Nearest recorded pixel; no clamping, interpolation, hole filling or resize."""
    rho=np.asarray(rho);precision=np.asarray(precision);xy=np.asarray(xy,float)
    if rho.ndim!=2 or rho.shape!=precision.shape or xy.ndim!=2 or xy.shape[1]!=2:
        raise ValueError('Expected aligned HxW inverse-depth/precision and Nx2 pixels')
    h,w=rho.shape
    valid=np.isfinite(xy).all(1)
    valid&=(xy[:,0]>=0)&(xy[:,1]>=0)&(xy[:,0]<w)&(xy[:,1]<h)
    rounded=np.rint(np.where(valid[:,None],xy,0)).astype(np.int64)
    valid&=(rounded[:,0]>=0)&(rounded[:,0]<w)&(rounded[:,1]>=0)&(rounded[:,1]<h)
    measurement=np.zeros(len(xy),np.float64);weight=np.zeros(len(xy),np.float64)
    ids=np.flatnonzero(valid);x,y=rounded[ids].T
    measurement[ids]=rho[y,x];weight[ids]=precision[y,x]
    valid&=np.isfinite(measurement)&np.isfinite(weight)&(measurement>0)&(weight>0)
    measurement[~valid]=0;weight[~valid]=0
    return measurement,weight,valid

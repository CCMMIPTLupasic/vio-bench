"""Estimate yaw from the component of feature motion perpendicular to the epipolar line."""
import numpy as np
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)
def dot(a,b):return np.sum(a*b,axis=-1)
def rays(x,K):
    return np.column_stack(((x-K[:2,2])/K.diagonal()[:2],np.ones(len(x))))

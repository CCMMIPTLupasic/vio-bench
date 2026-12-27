import numpy as np
from scipy.spatial.transform import Rotation
def norm(x):return np.linalg.norm(x,axis=1)

def rms(x):return np.sqrt(np.mean(norm(x)**2))

def align(x, y):
    a = x.mean(0)
    b = y.mean(0)
    U, s, V = np.linalg.svd(np.einsum("ij,ik->jk", x - a, y - b))
    U[:, -1] *= np.sign(np.linalg.det(U @ V))
    return np.einsum("ij,jk->ik", x - a, U @ V) + b


import numpy as np
from pathlib import Path
if __name__=='__main__':
    a=np.load('all.npy' if Path('all.npy').exists() else 'dev.npy')
    b=np.genfromtxt('terra_masked.csv',delimiter=',',names=True)[a[:,0].astype(int)]
    d=b['dt']*b['speed']
    p=np.linalg.norm(a[:,1:4],axis=1)
    for i in [225,585]:
        k=(a[:,0]>=i)&(a[:,0]<i+31)
        print(i,'median error',np.median(abs(d[k]-p[k])))
        print(np.c_[d,p,a[:,1:]][k][::4].round(3))

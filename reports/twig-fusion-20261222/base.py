import os,csv
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
cars=['m3ed','ponds','sand','city']
spot=['spot_easy','spot_hard','easy2','road1','plaza']
other=['summer','winter','rosario']
imu=cars+spot+['mh05']
speeds=cars+spot+other
routes=speeds+['mh05']
names=dict(zip(routes,['Tree Tunnel','Ponds Short','Sand 1','UCity','Spot Easy 1','Spot Hard','Spot Easy 2','Spot Road 1','Spot Penno','FoMo лето','FoMo зима','Rosario 03','EuRoC MH 05']))
def read(f):
    with open(f+'.csv')as stream:return list(csv.DictReader(stream))
def save(f,r):
    with open(f+'.csv','w')as stream:
        w=csv.DictWriter(stream,r[0]);w.writeheader();w.writerows(r)
def col(rows,k):return np.array([float(r[k])for r in rows])
def corr(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:return np.nan
    return np.corrcoef(x,y)[0,1]
def rho(x,y):return corr(rankdata(x),rankdata(y))
def get(n,k):
    with np.load(f'series/{n}.npz') as a:return a[k]

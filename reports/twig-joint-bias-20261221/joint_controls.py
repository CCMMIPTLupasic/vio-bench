from joint import estimate_bias,JointTurn
import numpy as np
def config(n,obs,k=0):
    sigma=np.load('result/'+n+'-sigma.npy')[k:]
    old=np.nan_to_num(obs['old'])
    p=estimate_bias(obs,sigma,1.)
    g=estimate_bias(obs,sigma,1.,nu=np.inf)
    return [('gaussian3',JointTurn(g[:,1],g[:,0]-old,g[:,2])),('state_only',JointTurn(p[:,1],p[:,0]-old,np.zeros_like(old)))]

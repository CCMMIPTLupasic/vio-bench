"""Estimate a KLT offset either from past visual disagreement or from a held-out calibration."""
from summary import read,ROUTES,save
from state import read_obs
from scipy.stats import t as student
import numpy as np
def calibrate():
    rows=read('vision')
    out=[]
    for n in ROUTES:
        train=[r for r in rows if r['route']!=n]
        e=np.array([float(r['klt']) for r in train])
        sd=np.array([float(r['std']) for r in train])
        out.append(dict(route=n,n=len(train),klt=student.fit(e)[1],standard=student.fit(e/sd)[1]))
    save('calibrate.csv',out)
def offsets(n,obs,k=0):
    cal=next(r for r in read('calibrate') if r['route']==n)
    sigma=np.load('result/'+n+'-sigma.npy')[k:]
    gap=obs['klt']-obs['graph']
    causal=np.zeros_like(gap)
    seen=[]
    for j in range(len(gap)):
        if np.isfinite(gap[j]+sigma[j]) and sigma[j]>0:
            if seen:causal[j]=np.median(seen)*sigma[j]
            seen.append(gap[j]/sigma[j])
    return {'normalized':np.nan_to_num(sigma)*float(cal['standard']),
            'absolute':np.full(len(gap),np.deg2rad(float(cal['klt']))),
            'online':causal}
if __name__=='__main__':calibrate()

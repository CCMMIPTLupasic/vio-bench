"""Measure response to injection with the same estimator on paired clocks."""
import io,sys,csv,zipfile
import numpy as np
from pathlib import Path

def read(z,path):
    return np.loadtxt(io.BytesIO(z.read(path+'/offset.txt')))
def paired(z,ds,base,control,mode,name):
    clean=read(z,f'c{base}/{ds}-single{mode}Six')
    perturbed=read(z,f'c{control}/{ds}-single{mode}{name}')
    _,i,j=np.intersect1d(clean[:,0],perturbed[:,0],return_indices=True)
    np.testing.assert_allclose(clean[i,3],perturbed[j,3],rtol=0,atol=1.e-6)
    return np.c_[clean[i,3],clean[i,1]-perturbed[j,1],clean[i,4],perturbed[j,4],clean[i,2],perturbed[j,2]]
def evaluate(z):
    rows=[];series={}
    for k,ds in enumerate(['m3ed','sand','ponds','city']):
        for kind,batch,mode in [('late',11+k if k<3 else 20,'Metric'),('early',27+k,'Feed')]:
            for n,dx in [('N1',-1),('P1',1),('P05',.5),('N05',-.5),('Jump',None),('Wave',None),('Vertical',None),('Yaw',None),('Yawneg',None)]:
                if ds=='city' and dx is None:continue
                c=(17+k if k<3 else 20) if dx is not None else 24+k
                if kind=='early':c=batch
                key=mode if kind=='early' or dx is not None else 'Auto'
                if f'c{c}/{ds}-single{key}{n}/offset.txt' not in z.namelist():continue
                clean=read(z,f'c{batch}/{ds}-single{mode}Six')
                q=read(z,f'c{c}/{ds}-single{key}{n}')
                np.testing.assert_allclose(clean[:,[0,3]],q[:,[0,3]],atol=1.e-6,rtol=0)
                t=clean[:,3]
                if n=='Jump':target=np.where(t<35,0.,np.where(t<75,1.,-1.))
                elif n=='Wave':target=np.sin(2.*np.pi*t/80.)
                elif dx is None:target=np.zeros_like(t)+np.nan
                else:target=np.full_like(t,dx)
                est=clean[:,1]-q[:,1]
                err=np.abs(est-target)
                series[ds+'_'+kind+'_'+n]=np.c_[t,target,est,clean[:,4],q[:,4]]
                valid=(clean[:,2]>=4)&(q[:,2]>=4)
                row=dict(ds=ds,stage=kind,test=n,blocks=len(t),active=valid.mean(),clean_support=np.median(clean[:,4]),support=np.median(q[:,4]),median=np.median(est),mae=np.mean(err),median_abs=np.median(err),p90_abs=np.quantile(err,.90),lag35='',lag75='')
                if n=='Jump':
                    for start,end,sign in [(35,75,1),(75,np.inf,-1)]:
                        ids=np.flatnonzero((t>=start)&(t<end))
                        # First three consecutive available predictions within 0.20 pixel.
                        m=np.convolve((abs(est[ids]-sign)<.2).astype(int),np.ones(3,dtype=int),'valid')
                        a=np.where(m==3)[0]
                        row['lag'+str(start)]=t[ids[a[0]]]-start if len(a) else np.nan
                rows.append(row)
    np.savez_compressed('response.npz',**series)
    with open('response.csv','w') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':
    with zipfile.ZipFile(sys.argv[1]) as z:evaluate(z)

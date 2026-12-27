"""GT only for measuring transverse mismatch in M3ED after replay. No interventions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import experiment as ex
from tools.native_joint.packet_scale import measure
from scipy.spatial.transform import Rotation,Slerp
from scipy.stats import rankdata
from unittest.mock import patch
import numpy as np
import os
from concurrent.futures import ProcessPoolExecutor
def auc(score,y):
    # Mean across directed pairs with positives and negatives. Ties count as 1/2.
    a=y.sum()
    return ((rankdata(score,axis=0)[y].sum(0)-a*(a+1)*.5)/(a*(len(y)-a)))
def one(n):
    a,_=ex.inputs(n)
    t=a['init' if n.startswith('klt') else 'native'][:,0]
    g,T,K=a['gt'],a['T'],a['K']
    q=Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(t.clip(g[0,0],g[-1,0]))
    p=np.column_stack([np.interp(t,g[:,0],x)for x in g[:,1:4].T])+q.apply(T[:3,3])
    cam=(q*Rotation.from_matrix(T[:3,:3])).as_matrix()
    f=np.diag(K)[:2];c=K[:2,2]
    all_rows=[]
    def record(self,packet,rows,keep,z):
        k=t.searchsorted(packet[0,0])
        assert np.all(t[k:k+3]==packet[:,0])
        i,j=(k+rows[:,:2].astype(int)).T
        u=np.c_[(rows[:,2:4]-c)/f,np.ones(len(rows))]
        r=np.einsum('nji,nj->ni',cam[j],p[i]-p[j])
        x=np.einsum('nji,nj->ni',cam[j],np.einsum('nij,nj->ni',cam[i],u))
        h=(r[:,:2]*x[:,2:]-x[:,:2]*r[:,2:])*f
        norm=lambda x:np.linalg.norm(x,axis=1)
        valid=(t[i]>=g[0,0])&(t[j]<=g[-1,0])&(t[i]<=g[-1,0])&(t[j]>=g[0,0])&(norm(r)>.02)&(x[:,2]>.1)&(norm(h)>1.e-7)
        u=h/np.maximum(1.e-9,norm(h)[:,None])
        error=rows[:,4:6]-c-f*x[:,:2]/np.maximum(.1,x[:,2:])
        cross=abs((error*u[:,::-1]*[1,-1]).sum(1))
        _,ratio,parallax,epi=measure(packet,rows,K,T)
        group=10*k+rows[:,0]*3+rows[:,1]
        all_rows.append(np.c_[group,keep,valid,rows[:,9]>0,cross,rows[:,7],rows[:,10],epi,parallax,rows[:,8],rows[:,11]])
        original(self,packet,rows,keep,z)
    original=ex.Audit.__call__
    with patch.object(ex.Audit,'__call__',record):
        ex.task((n,['base'],'audit'))
    x=np.vstack(all_rows)
    out=[]
    for support,keep in [('all',np.ones(len(x),bool)),('selected',x[:,1]==1),('extra',x[:,1]==0)]:
        y=x[keep&(x[:,2]>0)]
        initial=dict(route=n,support=support,rows=len(y),over1=int(sum(y[:,4]>1)),coverage=y[:,3].mean(),median_px=np.median(y[:,8]),below10=(y[:,8]<10).mean())
        y=y[y[:,3]>0]
        groups=np.split(y,np.where(np.diff(y[:,0]))[0]+1)
        assert len(groups)==len(np.unique(y[:,0]))
        for cut in [.5,1.,2.]:
            scores=[]
            for b in groups:
                label=b[:,4]>cut
                if label.any() and not label.all():
                    scores.append(auc(b[:,[5,6,7,9,10]],label))
            if scores:
                vals=np.mean(scores,axis=0)
                out.append(dict(**initial,threshold=cut,groups=len(scores),**dict(zip(['neighbours','centre','twig_epi','neighbours_long','centre_long'],vals))))
    return out
if __name__=='__main__':
    root=Path.cwd()
    (root/'point'/'ct').mkdir(parents=True,exist_ok=True)
    for k in ['data','features']:
        if not (root/'point'/k).exists():(root/'point'/k).symlink_to((root/k).resolve(),target_is_directory=True)
    os.chdir('point')
    with ProcessPoolExecutor(2) as pool:
        out=sum(pool.map(one,['m3ed','klt-ponds','klt-long','klt-sand','klt-spot_easy','klt-spot_hard']),[])
    ex.save('../point',out)

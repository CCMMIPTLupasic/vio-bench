"""GT interventions for diagnosis ONLY. Never for online use."""
from evaluate import task, patch, joint_packet, save
from rig import joint_packet as local
from geometry import derivatives
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from concurrent.futures import ProcessPoolExecutor
import csv
groups=[('m3ed','twig'),('m3ed','klt'),('ponds','klt'),('sand','klt')]
modes=['base','large','cross','local','shared','before','along','both']
class Geometry:
    def __init__(self,n):
        obs=np.load('inputs/'+n+'-obs.npz')
        gt=np.load('inputs/'+n+'-klt.npz')['gt']
        t=obs['t'];T=obs['T'];K=obs['K']
        self.t=t
        q=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:]))(t.clip(gt[0,0],gt[-1,0]))
        p=np.column_stack([np.interp(t,gt[:,0],x)for x in gt[:,1:4].T])+q.apply(T[:3,3])
        q=q*Rotation.from_matrix(T[:3,:3])
        self.ori=q.as_matrix();self.p=p
        self.valid=(t>=gt[0,0])&(t<=gt[-1,0])
        self.f=np.diag(K)[:2];self.c=K[:2,2]
        self.count=np.zeros(5,int)
    def corrections(self,k,rows):
        i,j=(rows[:,:2].astype(int)+k).T
        u=np.c_[(rows[:,2:4]-self.c)/self.f,np.ones(len(rows))]
        y=np.c_[(rows[:,4:6]-self.c)/self.f,np.ones(len(rows))]
        x=np.einsum('nji,nj->ni',self.ori[j],np.einsum('nij,nj->ni',self.ori[i],u))
        r=np.einsum('nji,nj->ni',self.ori[j],self.p[i]-self.p[j])
        d=x+rows[:,6:7]*r
        valid=self.valid[i]&self.valid[j]&(np.linalg.norm(r,axis=1)>.02)&(d[:,2]>.1)&(x[:,2]>.1)
        valid&=np.linalg.norm(np.cross(r,x)[:,:2],axis=1)>1.e-7
        idx=np.flatnonzero(valid)
        J,e,normal=derivatives(x[idx],y[idx],r[idx],self.f)
        total=rows[idx,4:6]-self.c-self.f*d[idx,:2]/d[idx,2:]
        np.testing.assert_allclose((total*normal).sum(1),e,atol=1.e-7)
        return idx,J,e,normal,total
    def change(self,packet,rows,keep,mode):
        k=np.argmin(abs(self.t-packet[0,0]));assert np.max(abs(self.t[k:k+3]-packet[:,0]))<1e-9
        ids=np.flatnonzero(keep);ix,J,e,n,total=self.corrections(k,rows[ids]);target=ids[ix]
        delta=e[:,None]*n
        self.count+=np.array([1,len(ids),len(ix),(abs(e)>1).sum(),0])
        if mode=='large':delta[abs(e)<=1]=0.
        if mode=='along':delta=total-delta
        if mode=='both':delta=total
        if mode in ('local','shared'):
            # Both comparisons use only directional groups with at least 10 tracks.
            change=np.zeros(len(e))
            for a,b in [(0,1),(1,0),(1,2),(2,1)]:
                s=(rows[target,0]==a)&(rows[target,1]==b)
                if s.sum()<10:continue
                q,sing,_=np.linalg.svd(J[s],full_matrices=False)
                q=q[:,sing>sing[0]*1.e-8]
                common=np.einsum('ij,j->i',q,np.einsum('ij,i->j',q,e[s]))
                change[s]=common if mode=='shared' else e[s]-common
            delta=change[:,None]*n
        self.count[4]+=(np.linalg.norm(delta,axis=1)>1.e-9).sum()
        fixed=rows.copy();fixed[target,4:6]-=delta
        return fixed

def run(item):
    n,c,m=item
    engine=joint_packet if c=='twig' else local
    g=Geometry(n)
    step=engine.JointStepper.step
    def injected(self,p,gyro,r):
        if m=='before':
            if r is not None and len(r):r=g.change(p,r,np.ones(len(r),bool),m)
        elif m!='base':
            self.diagnostic=lambda p,r,mask:g.change(p,r,mask,m)
        return step(self,p,gyro,r)
    with patch.object(engine.JointStepper,'step',injected):task((n,m,c))
    row=next(csv.DictReader(open(f'ct/{n}-{c}-{m}.csv')))
    row.pop('seconds',None)
    row.update(dict(zip(['packets','candidates','valid','over1','edited'],g.count)))
    return row

def collect(rows):
    for n,c in groups:
        a=[r for r in rows if r['route']==n and r['config']==c]
        if not a:continue
        for r in a:
            assert r['poses']==a[0]['poses']and r['paired']==a[0]['paired']
            r['pct']=100*(float(r['ape'])/float(a[0]['ape'])-1)
            for h in ('2','10'):r['drift'+h]=np.hypot(float(r['along'+h]),float(r['across'+h]))
    save('budget',rows)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as p:collect(list(p.map(run,[(n,c,m)for m in modes for n,c in groups])))

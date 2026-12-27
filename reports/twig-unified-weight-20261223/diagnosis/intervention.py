"""M3ED. GT is a diagnostic only, never used for the centre or baseline trials."""
from point_test import *
from tools.native_joint import dual_noise
def run(n):
    a,_=ex.inputs(n)
    t=a['init' if n.startswith('klt') else 'native'][:,0]
    g,T,K=a['gt'],a['T'],a['K']
    q=Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(t.clip(g[0,0],g[-1,0]))
    p=np.column_stack([np.interp(t,g[:,0],x)for x in g[:,1:4].T])+q.apply(T[:3,3])
    cam=(q*Rotation.from_matrix(T[:3,:3])).as_matrix()
    f=np.diag(K)[:2];c=K[:2,2]
    norm=lambda x:np.linalg.norm(x,axis=1)
    def replace(packet,rows,K,T,gain,noise,r,H,kind):
        if kind in ('empirical','pixel'):return original(packet,rows,K,T,gain,noise,r,H,kind)
        score=rows[:,10]
        if kind.startswith('gt'):
            k=t.searchsorted(packet[0,0])
            assert np.all(t[k:k+3]==packet[:,0])
            i,j=(k+rows[:,:2].astype(int)).T
            u=np.c_[(rows[:,2:4]-c)/f,np.ones(len(rows))]
            tr=np.einsum('nji,nj->ni',cam[j],p[i]-p[j])
            x=np.einsum('nji,nj->ni',cam[j],np.einsum('nij,nj->ni',cam[i],u))
            h=(tr[:,:2]*x[:,2:]-x[:,:2]*tr[:,2:])*f
            valid=(t[i]>=g[0,0])&(t[j]<=g[-1,0])&(t[i]<=g[-1,0])&(t[j]>=g[0,0])&(norm(tr)>.02)&(x[:,2]>.1)&(norm(h)>1.e-7)
            u=h/np.maximum(1.e-9,norm(h)[:,None])
            error=rows[:,4:6]-c-f*x[:,:2]/np.maximum(.1,x[:,2:])
            score=np.where(valid&(rows[:,9]>0),abs((error*u[:,::-1]*[1,-1]).sum(1)),0.)
        else:assert kind.startswith('centre')
        alpha=noise.pixel/np.hypot(noise.pixel,score)
        if kind.endswith('_iso'):
            return r*alpha[:,None],H*alpha[:,None,None]
        # Orthogonal to the scale column. Use only the model Jacobian, never GT, for the axis.
        j=H[:,:,9]
        v=j[:,::-1]*[1,-1]/np.maximum(1.e-9,norm(j)[:,None])
        W=np.eye(2)-(1-alpha)[:,None,None]*v[:,:,None]*v[:,None,:]
        np.testing.assert_allclose((W@H)[:,:,9],j,atol=1.e-9)
        return (W@r[:,:,None])[:,:,0],W@H
    original=dual_noise.apply
    with patch.object(dual_noise,'apply',replace):
        trials=ex.task((n,['base','pixel','centre_iso','centre_cross','gt_iso','gt_cross'],'experiment'))
    assert len(set(z['checksum'] for z in trials))==1
    np.testing.assert_allclose(np.load('ct/'+n+'-pixel.npz')['path'],np.load('../../ct/'+n+'-pixel.npz')['path'],atol=1.e-6,rtol=0.)
    return trials
if __name__=='__main__':
    root=Path.cwd()
    (root/'trial'/'ct').mkdir(parents=True,exist_ok=True)
    for k in ['data','features']:
        if not (root/'trial'/k).exists():(root/'trial'/k).symlink_to((root/k).resolve(),target_is_directory=True)
    os.chdir('trial')
    with ProcessPoolExecutor(3) as pool:
        out=sum(pool.map(run,['m3ed','klt-ponds','klt-long','klt-sand','klt-spot_easy','klt-spot_hard']),[])
    ex.save('../intervention',out)

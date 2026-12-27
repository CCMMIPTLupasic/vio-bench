from base import *
from depth_model import features,expit
import sys,time
sys.path.append(os.environ.get('PREV','../twig-residuals-20261222'))
from transfer_klt import (obs,GT,stored_from,P,delay,retime,joint_packet,motion_bias,streaming,TUNING,score,independent,patch)
wide_run='--wide'in sys.argv
folder='sweep/' if wide_run else 'matched/'
Path(folder).mkdir(exist_ok=True)
def run(n):
    a=obs(n);t=a['t'];s=a['stamps'];w=a['rates']
    h=stored_from(n);init=h['init'];corr=np.load(P/f'bias_obs/{n}-online.npy')
    trace=delay(t,s,w,np.load(P/f'optical/{n}.npz')['pnp'][:,:3])[:,0]
    st,w,acc=retime(t,s,w,a['acc'],trace)
    extra=np.load('apecache/'+n+'.npz')['extra'].astype(float)
    obs0=np.load('apecache/'+n+'-obs.npy').astype(float)
    x=features(a['rows'][:,6].astype(float)*a['fb'],extra[:,1],extra[:,2],*obs0.T)
    orig=joint_packet._ray_weights
    def measure(i,j,K,g,v):
        assert j==i+2 and not np.isinf(corr[i]).any()
        return corr[i].copy()if np.isfinite(corr[i]).all()else None
    results=[];paths={}
    if wide_run:
        wide=np.load('apecache/'+n+'-wide.npz')['extra'].astype(float)
        np.testing.assert_allclose(wide[:,1],extra[:,0],rtol=.00002,atol=.00005)
    for mode in (('base','avg2','avg10','avg20') if wide_run else ('base','avg5','patch','both','spread')):
        val=a['rows'].astype(float)
        if mode=='avg5':val[:,6]=extra[:,0]/a['fb']
        elif mode.startswith('avg'):val[:,6]=wide[:,[2,5,10,20].index(int(mode[3:]))]/a['fb']
        blocks=np.split(val,a['cut'][:-1])
        if mode in ('patch','both','spread'):
            if mode=='spread':
                weight=1/(1+extra[:,1]**2)
            else:
                coef=next(r for r in read('depth_coefs') if r['route']==(n if n in cars else 'all') and r['model']==mode)
                weight=expit(-np.einsum('ij,j->i',x,[float(coef['b'+str(k)])for k in range(6)]))
            factors=np.split(weight,a['cut'][:-1])
        def refine(rows,K,power):
            weights=orig(rows,K,power)
            if mode=='base' or mode.startswith('avg'):return weights
            lookup={r.tobytes():q for r,q in zip(blocks[packet],factors[packet])}
            u=np.array([lookup[r.tobytes()] for r in rows])
            y=weights*u
            return y/y.mean()
        model=streaming.PoseStream(a['T'],a['K'],st,w,acc,tuning=TUNING)
        out=[]
        with patch.object(motion_bias,'image_correction',measure),patch.object(joint_packet,'_ray_weights',refine):
            for i,z in enumerate(init):
                packet=(i-2)//2
                out.extend(model.push(z,z,i,lambda:blocks[packet]))
        path=np.array(out)
        if mode=='base':np.testing.assert_allclose(path,h['base'],atol=1.e-6,rtol=0.)
        extra_ref=dict(live=init,gt=a['gt'],lever=np.zeros(3))
        m=score(extra_ref,path);k,ape=independent(extra_ref,path)
        assert k==m['paired']and abs(m['ape']-ape)<1e-6
        results.append(dict(route=n,model=mode,**m))
        paths[mode]=path
    for r in results:
        assert r['paired']==results[0]['paired']
        r['pct']=100*(r['ape']/results[0]['ape']-1)
    print(n,[(r['model'],round(r['pct'],3))for r in results],flush=True)
    save(folder+n,results);np.savez_compressed(folder+n+'.npz',**paths)
    return results
if __name__=='__main__':
    out=[]
    for n in GT:
        if Path(folder+n+'.csv').exists():out.extend(read(folder+n));continue
        out.extend(run(n))
    save('radii' if wide_run else 'ape',out)

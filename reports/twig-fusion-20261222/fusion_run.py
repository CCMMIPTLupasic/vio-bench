"""Re-estimate live KLT trajectory with cached front-end. Reference read for scoring only."""
from base import *
from transfer_klt import obs,GT,stored_from,P,delay,retime,joint_packet,motion_bias,streaming,TUNING,score,independent,patch
from rig import velocity_window as vw
from contextlib import ExitStack
from time import perf_counter
from scipy.spatial.transform import Rotation
D=Path(os.environ.get('DEP','deps'))
MODES=['base','avg20','positive','negative','depth_only','pnp_only','shuffle','joint','joint5','joint20','no_pixel','no_depth','no_gyro','no_speed']
def load(n):
    a=obs(n);t=a['t'];s=a['stamps'];w=a['rates']
    h=stored_from(n);init=h['init'];corr=np.load(P/f'bias_obs/{n}-online.npy')
    trace=delay(t,s,w,np.load(P/f'optical/{n}.npz')['pnp'][:,:3])[:,0]
    st,w,acc=retime(t,s,w,a['acc'],trace)
    extra=np.load(D/'apecache'/f'{n}.npz')['extra'].astype(float)
    obs0=np.load(D/'apecache'/f'{n}-obs.npy').astype(float)
    wide=np.load(D/'apecache'/f'{n}-wide.npz')['extra'].astype(float)
    assert len(extra)==len(obs0)==len(wide)==len(a['rows'])
    return a,init,st,w,acc,corr,np.c_[obs0,extra,wide[:,-1]]
def run(n,mode,inputs,savepath=True):
    a,init,st,w,acc,corr,meta=inputs
    def measure(i,j,K,g,v):
        assert j==i+2 and not np.isinf(corr[i]).any()
        return corr[i].copy()if np.isfinite(corr[i]).all()else None
    clock=perf_counter();model=streaming.PoseStream(a['T'],a['K'],st,w,acc,tuning=TUNING)
    val=a['rows'].astype(float);orig=val[:,6].copy()
    cuts=a['cut'][:-1];raw=np.split(val.copy(),cuts)
    avg=meta[:,-1]/a['fb']
    if mode=='positive':val[:,6]=np.minimum(orig,avg) # increase Z only
    if mode=='negative':val[:,6]=np.maximum(orig,avg)
    if mode in ('range_equal','mask_equal'):val[:,6]=np.load('strict/'+n+'.npz')['disparity'][:,int(mode=='mask_equal')].astype(float)/a['fb']
    if mode=='joint5':val[:,6]=meta[:,2]/a['fb']
    if mode in ('early20','joint_early20','centered','common','avg20','joint20','depth_only','pnp_only','shuffle') or mode.startswith(('no_','shuffle')):val[:,6]=avg
    parts=np.split(val,cuts);features=np.split(meta,cuts)
    if mode in ('centered','common'):
        for g,b in zip(parts,raw):
            if len(g):
                median=np.median(g[:,6]/b[:,6])
                if mode=='common':g[:,6]=b[:,6]*median
                else:g[:,6]/=median
    if mode.startswith('shuffle'):
        rng=np.random.default_rng(int(mode[7:]or 42))
        for g,b in zip(parts,raw):
            if len(g):
                g[:,6]=b[:,6]*rng.permutation(g[:,6]/b[:,6])
    ref=joint_packet.JointStepper.step
    log=[];rowsout=[]
    def record(state,p,gyro,rows):
        b=raw[packet]
        if mode=='pnp_only' and rows is not None:rows=b
        out,info=ref(state,p,gyro,rows)
        datum=[packet,p[0,0],*info]
        if mode=='base'and rows is not None and len(rows):
            alt=joint_packet.bridge(p,gyro) if info[0]else p
            _,rat,px,epi=joint_packet.measure(alt,rows,state.K,state.T)
            keep,cnt=joint_packet._support(rat,px,epi,state.noise)
            assert cnt==info[2]
            if cnt>=state.noise.min_tracks:
                q=features[packet][:,-1]/(rows[:,6]*a['fb'])
                wt=joint_packet._ray_weights(rows[keep],state.K,state.noise.ray_power)
                med=joint_packet._weighted_median
                r=rat[keep];old=med(r,wt);new=med(r/q[keep],wt)
                rowsout.append([packet,len(rows),cnt,np.linalg.norm(np.diff(p[:,1:4],axis=0),axis=1).sum(),old,new,np.mean(np.log(q)),np.mean(np.log(q[keep])),np.median(np.log(q[keep])),np.median(rows[:,6]),np.median(rows[keep,6]),(q[keep]<1).mean()])
        log.append(datum)
        return out,info
    def gate(p,g,points):
        return pnp(p,g,raw[packet] if points is not None else None)
    out=[];solver=None
    with ExitStack()as stack:
        stack.enter_context(patch.object(motion_bias,'image_correction',measure))
        stack.enter_context(patch.object(joint_packet.JointStepper,'step',record))
        if mode=='depth_only':
            pnp=model.turn_check.packet
            stack.enter_context(patch.object(model.turn_check,'packet',gate))
        if mode.startswith(('joint','no_')):
            from unified import Unified
            solver=Unified(model,mode)
            solver.install(stack)
        for i,z in enumerate(init):
            packet=(i-2)//2
            if solver is not None and i>=2 and i%2==0:
                solver.prepare(parts[packet],features[packet])
            out.extend(model.push(z,z,i,lambda:parts[packet]))
    path=np.array(out);elapsed=perf_counter()-clock
    assert np.isfinite(path).all()
    np.testing.assert_array_equal(path[:,0],init[:,0])
    if n in GT and mode in ('base','avg20'):
        expected=np.load(D/'sweep'/f'{n}.npz')[mode]
        np.testing.assert_allclose(path,expected,rtol=0.,atol=1.e-6)
    r=dict(live=init,gt=a['gt'],lever=np.zeros(3))
    m=score(r,path);k,ape=independent(r,path)
    assert k==m['paired']and abs(m['ape']-ape)<1e-6
    m=dict(route=n,model=mode,**m,seconds=elapsed)
    if savepath:
        file='runs/'+n+'-'+mode
        np.savez_compressed(file+'.npz',path=path,history=np.array(log),selected=np.array(rowsout),scales=np.array(solver.stats if solver else []))
        save(file,[m])
    print(n,mode,round(m['ape'],6),round(elapsed,2),flush=True)
    return m
if __name__=='__main__':
    import sys
    for n in GT:
        x=load(n)
        for model in (sys.argv[1:]or MODES):
            if not Path('runs/'+n+'-'+model+'.csv').exists():run(n,model,x)

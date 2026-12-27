from holdout import *
from latent import Filter,solve
from functools import partial
from concurrent.futures import ProcessPoolExecutor
F=Path(os.environ.get('FUS','fusion'))
variants=['state','instant','cut','plug']
def experiment(n,kind,data,write=True,inject=0.,fixed=None):
    a,init,st,w,acc,corr,meta=data
    rows=a['rows'].astype(float);fb=float(a['fb']);d=rows[:,6]*fb
    pixel=kind.startswith('px')
    if inject:
        assert pixel
        rows[:,6]+=inject/fb
    b=np.log(d/meta[:,-1])
    if kind=='cut':
        same=np.load(F/'strict'/f'{n}.npz')['disparity'][:,0].astype(float)
        b=np.log(same/meta[:,-1])
    parts=np.split(rows,a['cut'][:-1]);signals=np.split(b,a['cut'][:-1])
    def measure(i,j,K,g,v):
        assert j==i+2
        return corr[i].copy() if np.isfinite(corr[i]).all() else None
    model=streaming.PoseStream(a['T'],a['K'],st,w,acc,tuning=TUNING)
    state=Filter();state.fb=fb
    original=joint_packet._solve
    ref=joint_packet.JointStepper.step
    log=[];out=[];bias=0.;unc=.5**2
    affine=kind.endswith("affine")
    safe=kind.startswith("px_full_interval")
    dynamic=kind.startswith("px_full_rw")
    coeff=np.zeros(2);cov=.25*np.eye(2);diffusion=0.;ticks=0;last=0.
    def record(stepper,p,gyro,tracks):
        nonlocal bias,unc,diffusion,ticks,last
        now=p[-1,0];dt=now-last if ticks else 0.
        increment=np.zeros(2);post=cov.copy()
        stats=np.full(3,np.nan);z,r,mu,var,q=np.zeros(5)
        def local(*args,**kwargs):
            if kind.startswith("px_full") or kind=="px_lag":
                p,g,pts,K,T,gain,start,noise,weights=args
                # Additional points contribute only to calibration of future packets.
                source=calib
                if kind=="px_lag":source=pts
                if kind.startswith("px_full_margin"):
                    raw=tracks[:,6]*fb+mu-1.5
                    source=calib[raw>2.+float(kind[-1])*.5]
                if kind=="px_full_epi":
                    _,_,px,epi=joint_packet.measure(p,tracks,K,T)
                    source=calib[epi<noise.cross_track_px]
                if len(source)<noise.min_tracks:
                    stats[:]=0.,var,0.
                    return original(*args,**kwargs)
                if safe:
                    # Initialize at the gain implied by the calibration linearization point.
                    _,rat,px,epi=joint_packet.measure(p,source,K,T)
                    keep,cnt=joint_packet._support(rat,px,epi,noise)
                    if cnt>=noise.min_tracks:
                        gain=joint_packet._weighted_median(rat[keep],joint_packet._ray_weights(source[keep],K,noise.ray_power))
                wr=joint_packet._ray_weights(source,K,noise.ray_power)
                if affine:
                    pred=cov.copy();pred[0,0]+=diffusion*dt
                    increment[:],post[:]=solve(p,g,source,K,T,gain,start,noise,wr,variance=pred,fb=fb,sigma=.5)
                    stats[:]=increment[0],post[0,0],post[0,1]
                else:_,stats[:]=solve(p,g,source,K,T,gain,start,noise,wr,variance=var,fb=fb,sigma=.5 if kind!="px_full" else 0.)
                return original(*args,**kwargs)
            dx,stats[:]=solve(*args,**kwargs,variance=var,fb=fb if pixel else None,sigma=.5 if kind=="px_noise" else 0.)
            return dx
        if pixel and tracks is not None and len(tracks):
            mu,var=(fixed,0.) if fixed is not None else (bias,unc+diffusion*dt)
            tracks=tracks.copy();tracks[:,6]-=mu/fb
            calib=tracks
            if affine:
                tracks[:,6]-=coeff[1]*(tracks[:,2]-stepper.K[0,2])/stepper.K[0,0]/fb
                z,r=coeff[1],cov[1,1]
                if safe:
                    # Common amount for every ray of the 640-pixel image.
                    width=abs(z)*320./stepper.K[0,0]
                    applied=np.sign(mu)*max(0.,abs(mu)-width)
                    if kind=="px_full_interval_lower_affine":applied=mu-width
                    tracks=calib.copy()
                    tracks[:,6]+=(mu-applied)/fb
                    if kind in ("px_full_interval_affine","px_full_interval_lower_affine"):
                        tracks[:,6]+=z*(tracks[:,2]-stepper.K[0,2])/stepper.K[0,0]/fb
                    q=applied
            assert (tracks[:,6]>0).all()
        elif tracks is not None and len(tracks):
            z,r,mu,var,q=state.update(tracks,signals[packet])
            if kind=='instant':mu,var=z,r
            if kind=='zero':mu,var=0.,1.e-16
            tracks=tracks.copy();tracks[:,6]*=np.exp(-mu)
        if kind!='plug' and var>0:
            with patch.object(joint_packet,'_solve',local):output,info=ref(stepper,p,gyro,tracks)
        else:output,info=ref(stepper,p,gyro,tracks)
        if fixed is None and pixel and kind!="px_reset" and stepper.covariance is not None:
            if dynamic and ticks:
                value=(stats[0]**2+stats[1]-unc)/dt
                diffusion=max(0.,diffusion+(value-diffusion)/ticks)
            if affine:
                coeff[:]+=increment;cov[:]=post
            ticks+=1;last=now
            if not safe:q=diffusion
            bias+=stats[0];unc=stats[1]
        log.append([packet,p[0,0],*info,z,r,mu,var,q,*stats]);return output,info
    with patch.object(motion_bias,'image_correction',measure),patch.object(joint_packet.JointStepper,'step',record):
        for i,z in enumerate(init):
            packet=(i-2)//2
            out.extend(model.push(z,z,i,lambda:parts[packet]))
    path=np.array(out)
    np.testing.assert_array_equal(path[:,0],init[:,0]);assert np.isfinite(path).all()
    if write:
        r=dict(live=init,gt=a['gt'],lever=np.zeros(3))
        m=score(r,path);k,ape=independent(r,path)
        assert k==m['paired']and abs(m['ape']-ape)<1e-6
        file='runs/'+n+'-'+kind
        np.savez_compressed(file+'.npz',path=path,history=np.array(log))
        save(file,[dict(route=n,model=kind,**m)])
        print(n,kind,round(ape,5),flush=True)
    return path,np.array(log)
def job(n):
    data=load(n) if n in GT else cached(n)
    for kind in variants:experiment(n,kind,data)
if __name__=='__main__':
    with ProcessPoolExecutor(2)as pool:list(pool.map(job,GT+TEST))

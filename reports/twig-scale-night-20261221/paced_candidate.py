"""Replay a recorded graph on its original anchor schedule, recomputing stereo and KLT."""
from validate_candidate import *
from tools.native_joint.anchor_stream import Anchor
from tools.native_joint.horizon_scale import HorizonScale
output=Path('strict_timing');output.mkdir(exist_ok=True)
def paced(n):
    a=load(n);root=Path('frames')/n;aux=dict(np.load(root/'imu.npz'))
    fb=float(aux['fb']);engine=stereo_input.matcher(settings)
    t=a['head'][:,0]
    np.testing.assert_allclose(t,aux['clock'],rtol=0.,atol=1.e-7)
    np.testing.assert_allclose(np.diff(t),.12,rtol=0.,atol=1.e-6)
    window=VelocityWindow(a['stamps'],a['acc'],observer=True)
    window.enable_acceleration_gate(.005);window.require_motion=True
    guard=StereoGuard(fb);tilt=GyroTilt(speed_mps=3.)
    turn=TurnConsensus();guard.turns=turn.turns
    anchor=Anchor();anchor.scale=HorizonScale()
    cache={}
    observe=packet_scale.packet_observer(lambda i:cache[i][0],lambda i:cache[i][1:],sample_maps)
    def frame(i):
        left,right=[cv2.imread(str(root/f'{i:05d}-{k}.png'),0) for k in (0,1)]
        z=stereo_input.metric_depth(engine.compute(left,right),fb)
        rho,w=inverse_depth_prior(z,z_min=.3,z_max=fb/2,sigma_abs_m=.03,sigma_rel=.02,max_precision=1e6,noise_model='disparity',sigma_disp_px=.5,stereo_fb=fb)
        mask=w>0;d=rho[mask].astype(float)+1.5/fb
        keep=(d>2/fb)&(d<1/.3)
        rho[mask]=np.where(keep,d,0);w[mask]=np.where(keep,w[mask],0)
        cache[i]=(left,rho,w)
    def push(i):
        g=a['gyro'][i];p=a['pre'][i];j=(i-1)//2
        turn.push(a['native'][i])
        v=tilt.advance(p,g[:4],bool(g[4]),window.impulse)
        u=turn.advance(v,bool(g[4]),window.impulse)
        C=a['cov'][j] if i else None
        if C is not None and np.isnan(C).all():C=None
        return window.advance(u,g[:4],bool(g[4]),a['log'][j,1] if i else 1.,C)
    k=0;rows=[];marks=[];now=time.perf_counter;origin=now()
    for i,stamp in enumerate(t):
        due=origin+(stamp-t[0])
        pause=due-now()
        if pause>0:time.sleep(pause)
        start=now();frame(i);ready=now();computed=False
        while k<len(a['pre']) and a['pre'][k,0]<=a['at'][i]:
            assert k<=i
            if k:
                obs=observe(k-2).astype(np.float32).astype(float)
                window.stereo_cue=guard.update(obs,t[k-2:k+1],aux['stamps'],aux['rates'],aux['T'],aux['K'])
                assert not push(k-1)
                computed=True
                del cache[k-2],cache[k-1]
            y=push(k);anchor.update(a['native'][k],y[-1]);k+=2
        assert anchor.time==a['at'][i] and len(cache)<=20
        rows.append(anchor.apply(a['head'][i:i+1])[0])
        end=now()
        marks.append([i,stamp,(start-due)*1.e3,(ready-start)*1.e3,(end-start)*1.e3,(end-due)*1.e3,int(computed)])
    p=np.asarray(rows);m=np.asarray(marks)
    pos,rot=e.validate(p,np.load(f'paths/{n}-strict.npz')['p'])
    r=e.score(a,p)
    np.savez_compressed(output/(n+'.npz'),p=p,times=m)
    return dict(route=n,frames=len(p),seconds=t[-1]-t[0],ape=r['ape'],median=np.median(m[:,4]),mean=m[:,4].mean(),p95=np.percentile(m[:,4],95),peak=max(m[:,4]),stereo_p95=np.percentile(m[:,3],95),latency_p95=np.percentile(m[:,5],95),latency_max=max(m[:,5]),late=int((m[:,5]>120.).sum()),maxpos=pos,maxrot=rot)
if __name__=='__main__':
    rows=[]
    for n in ('sand','ponds','city'):
        r=paced(n);print(time.ctime(),r,flush=True);rows.append(r)
        save('strict-timing.csv',rows)

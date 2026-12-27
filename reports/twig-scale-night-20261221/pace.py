"""Wall-clock KLT + gyro surrogate. No CT3 or neural graph. No GT before scoring."""
from feature import *
import csv
result_dir=Path('paced');result_dir.mkdir(exist_ok=True)
names=records+fresh+('spot_easy','spot_hard')
variants=('base','guard','rescue20','contrast')
def replay_live(n,mode,pace=True):
    path=Path('frames')/n;aux=dict(np.load(path/'imu.npz'))
    stamps=aux['stamps'];T=aux['T'];C=T[:3,:3];K=aux['K'];fb=float(aux['fb'])
    t=aux['clock'];t=t[:len(t)-(len(t)+1)%2]
    base=stream(aux)
    if mode!='base':base.enable_stereo_guard(fb,limit=.20)
    engine=stereo_input.matcher(settings)
    enhancer=cv2.createCLAHE(clipLimit=3.,tileGridSize=(8,8))
    def frame(i):
        image=pixel(n,i);right=cv2.imread(str(path/f'{i:05d}-1.png'),0)
        z=stereo_input.metric_depth(engine.compute(image,right),fb)
        rho,w=inverse_depth_prior(z,z_min=.3,z_max=fb/2,sigma_abs_m=.03,sigma_rel=.02,max_precision=1e6,noise_model='disparity',sigma_disp_px=.5,stereo_fb=fb)
        m=w>0;rho[m]=rho[m].astype(float)+1.5/fb
        invalid=(rho<=2/fb)|(rho>=1/.3)
        rho[invalid]=0.;w[invalid]=0.
        row={'image':image,'rho':rho,'w':w}
        if mode!='contrast':row['raw']=features(image,rho,w,'base')
        return row
    def anchors(row,enhanced):
        if not enhanced:return row['raw']
        if 'enhanced' not in row:
            row['enhanced']=features(enhancer.apply(row['image']),row['rho'],row['w'],'clahe')
        return row['enhanced']
    def directed(i,j,enhanced):
        src,u,d=anchors(cache[i],enhanced)
        return packet_scale.track_rows(src,anchors(cache[j],enhanced)[0],u,d,i,j)
    cache=[];y=[];timing=[];missed=0
    rot=Rot.identity();p=np.zeros(3);vel=np.zeros(3);last=-np.inf
    origin=time.perf_counter()
    for k,clock in enumerate(t):
        due=origin+(clock-t[0])
        if pace:
            wait=due-time.perf_counter()
            if wait>0:time.sleep(wait)
        start=time.perf_counter()
        cache.append(frame(k))
        stereo_ready=time.perf_counter()
        before=len(y)
        if k==0:
            pose=np.r_[clock,p,rot.as_quat()]
            y.extend(base.push(pose,pose,cache[0]['image'],lambda:None))
        elif k%2==0:
            packet=[]
            for i,j in [(0,1),(1,0),(1,2),(2,1)]:
                d=directed(i,j,mode=='contrast')
                if mode=='rescue20' and len(d)<20:
                    alt=directed(i,j,True)
                    if len(alt)>len(d):d=alt
                packet.append(d)
            obs=np.vstack(packet).astype(np.float32).astype(float)
            for i in (0,1):
                idx=k-2+i;u=t[idx:idx+2];dt=u[1]-u[0]
                end=stamps.searchsorted(u[-1],side='right')
                lo=stamps.searchsorted(u[0],side='right')-1
                inc=integrate(u,stamps[lo:end],aux['rates'][lo:end])[-1];rel=inc.as_matrix()
                trans=solve(obs,K,C.T@rel@C,i,i+1)
                if trans is not None:
                    vel=(C@trans+T[:3,3]-rel@T[:3,3])/dt;last=u[1]
                else:
                    missed+=1
                    if u[1]-last>.36+1.e-6:vel=np.zeros(3)
                p=p+rot.apply(vel*dt);rot=rot*inc
                pose=np.r_[u[1],p,rot.as_quat()]
                y.extend(base.push(pose,pose,cache[i+1]['image'],lambda:obs))
            cache=cache[-1:]
        end=time.perf_counter()
        timing.append([k,clock,(start-due)*1.e3,(stereo_ready-start)*1.e3,(end-start)*1.e3,(end-due)*1.e3,len(y)-before])
    actual=np.array(y);times=np.array(timing)
    assert len(actual)==len(t) and np.allclose(t,actual[:,0],rtol=0.,atol=1.e-9)
    # Check against the independent offline implementation after the stream ends.
    if mode in ('base','guard'):
        src=Path('spot')/f'{n}-1.5-plain.npz' if n.startswith('spot') else more/f'{n}.npz'
        e.validate(actual,np.load(src)[mode])
    if mode=='contrast' and n in records+fresh:e.validate(actual,np.load(dst/f'{n}-clahe.npz')['guard'])
    if mode=='rescue20' and n.startswith('spot'):e.validate(actual,np.load(Path('spot')/f'{n}-1.5-rescue20.npz')['guard'])
    a=dict(gt=reference(n),lever=np.zeros(3),live=actual)
    r=e.score(a,actual)
    if mode=='rescue20' and n in records+fresh:
        check=next(v for v in csv.DictReader(open('rescue/'+n+'.csv')) if int(v['threshold'])==20 and v['model']=='klt')
        assert abs(r['ape']-float(check['ape']))<1e-6
    frame_dt=np.median(np.diff(t))*1.e3
    latency=np.repeat(times[:,5],times[:,6].astype(int))+(np.repeat(times[:,1],times[:,6].astype(int))-t)*1.e3
    return dict(route=n,mode=mode,frames=len(t),source_s=t[-1]-t[0],missing=missed,ape=r['ape'],median_ms=np.median(times[:,4]),mean_ms=np.mean(times[:,4]),p95_ms=np.percentile(times[:,4],95),peak_ms=times[:,4].max(),stereo_med_ms=np.median(times[:,3]),p95_latency_ms=np.percentile(latency,95),peak_latency_ms=latency.max(),late=int((times[:,5]>frame_dt).sum()),end_ms=times[-1,5]),times
if __name__=='__main__':
    stable_bias()
    pilot='--pilot' in sys.argv
    for ix,n in enumerate(('penno_night','sand') if pilot else names):
        for mode in (variants if ix%2==0 else variants[::-1]):
            if (result_dir/'stop').exists():raise SystemExit()
            fn=result_dir/f'{n}-{mode}.csv'
            if not pilot and fn.exists():continue
            summary,values=replay_live(n,mode,not pilot)
            if not pilot:
                save(str(fn),[summary])
                np.save(fn.with_suffix('.npy'),values)
            print(time.strftime('%H:%M:%S'),n,mode,summary['frames'],np.round([summary[k] for k in ('ape','mean_ms','p95_ms','peak_ms')],3),flush=True)

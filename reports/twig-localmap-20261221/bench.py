from estimate_map import *
from collections import deque
import resource,sys,json,platform
def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
now=time.perf_counter_ns
def bench(stride,cap,iters):
    rows=[];base=peak_mib()
    for n in ROUTES:
        d=load(n);W=world_from_cam(d);recent=deque(maxlen=3)
        E=stereo();B=Builder(d['K'],(400,640),stride)
        for k,i in enumerate(d['idx']):
            t0=now()
            a,b=[cv2.imread(str(ROOT/n/f'{i:05d}-{j}.png'),0) for j in [0,1]]
            t1=now()
            z=stereo_z(E,a,b,d['fb'])
            t2=now()
            grid=B.build(z)
            t3=now()
            if len(recent)==3:
                targets=[(g,inverse(w)@W[k-1]) for g,w in reversed(recent)]
                match=register(grid,targets,inverse(W[k-1])@W[k],d['K'],iters=iters,cap=cap)
                t4=now()
                # Release references to evicted frames.
                del targets
                rows.append(dict(route=n,idx=i,success=int(match is not None),io=(t1-t0)*1e-6,
                    stereo=(t2-t1)*1e-6,build=(t3-t2)*1e-6,align=(t4-t3)*1e-6,extra=(t4-t2)*1e-6,
                    total=(t4-t1)*1e-6,bytes=grid.grid.nbytes))
            recent.append((grid,W[k].copy()))
    info=dict(machine=platform.machine(),os=platform.system(),cv=cv2.__version__,threads=cv2.getNumThreads(),stride=stride,cap=cap,iters=iters,
       start_peak_mib=base,peak_mib=peak_mib(),keyframe_bytes=rows[0]['bytes'],camera_rays_bytes=B.ray.nbytes)
    file='bench'+str(stride)
    save(file+'.csv',rows)
    with open(file+'.json','w')as f:json.dump(info,f,indent=2)
    print(info,len(rows),np.mean([r['success']for r in rows]))
    for tag in ('io','stereo','build','align','extra','total'):
        x=np.array([r[tag]for r in rows])
        print(tag,np.round([np.mean(x),*np.percentile(x,[50,95,99])],4))
if __name__=='__main__':bench(*map(int,sys.argv[1:]))

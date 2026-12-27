from stencil import *
import platform
def bench():
    n='m3ed'
    a=load(n);rows=[]
    for k in range(0,972,10):
        fr,to=image(n,k),image(n,k+1)
        z=a['obs'][k]
        x=z[(z[:,0]==0)&(z[:,1]==1)]
        if len(x)<8:continue
        origin=x[:,4:6]
        def batch(offsets):
            u=(origin[:,None]+offsets[None]).reshape(-1,2)
            v,_,_=track(to,fr,u)
            track(fr,to,v,u)
        batch(OFF[1:3])
        for off in (OFF[1:],OFF[1:3]):
            timings=[]
            for _ in range(3):
                start=perf_counter()
                batch(off)
                timings.append(1000*(perf_counter()-start))
            rows.append(dict(frame=k,corners=len(x),neighbors=len(off),ms=np.median(timings)))
    for i in [2,4]:
        a=[r for r in rows if r['neighbors']==i]
        print(i,platform.machine(),len(a),np.median([r['corners']for r in a]),np.percentile([r['ms']for r in a],[50,95]))
    save('cost',rows)
if __name__=='__main__':bench()

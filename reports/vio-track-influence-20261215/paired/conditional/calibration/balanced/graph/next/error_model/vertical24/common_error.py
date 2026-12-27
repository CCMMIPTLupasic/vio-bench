"""Finite-difference response to coherent metric errors in post-graph KLT pairs.
Both signs are evaluated on exactly the same observations. Ground truth only scores APE.
"""
from gate_confirm import *
from dataclasses import dataclass
import time,sys
def distort(a,on,seconds,kind,amount,side):
    obs=dict(a['obs'])
    t=a['native'][::2,0]
    starts=np.flatnonzero((t[:-1]>=on)&(t[:-1]<on+seconds))
    count=0;total=0
    for j in starts:
        i=2*j
        if i not in obs:continue
        row=obs[i].copy()
        if not len(row):continue
        x=(row[:,2]+row[:,4])*.5
        use=np.ones(len(row),dtype=bool)
        if kind!='whole':
            # A contiguous, one-sided portion of image support. Its side is balanced by event index.
            use=x<=np.quantile(x,.33) if side else x>=np.quantile(x,.67)
        if kind in ('whole','patch'):
            row[use,6]/=(1.+amount)
        elif kind=='flow':
            row[use,4:6]+=amount*(row[use,4:6]-row[use,2:4])
        else:raise KeyError(kind)
        obs[i]=row;count+=int(use.sum());total+=len(row)
    return dict(a,obs=obs),starts,count,total

def outputs(a):
    y=corrected(a,'half');o=observations(a,y)
    yield 'current',a['y']
    yield 'vertical',y
    yield 'fixed',aggregate(y,history(a,o,Options(prior='fixed'),nlag=4)[0],4)
    h,_=history(a,clipped(o),Options(unc=2.),nlag=4)
    yield 'joint',aggregate(y,h,4)
    yield 'last',revise(y,h,0)
    z=prep(a);f=gate_inputs(a,z)
    d,b=predict_es(a,z,replace(round_es,span=6.5));d0=parameters('half').delta(z)
    w=weights(z,'mild',d-d0,f,b)
    yield 'observer',complete(a,rotate(a['post'],d0+w[:,None]*(d-d0)))
def calculate(a,n,v,on,duration,kind,amp,idx,base,nominal):
    payload=[];control={}
    for sign in (-1,1):
        raw_input,block,affected,total=distort(a,on,duration,kind,sign*amp,idx%2)
        b=observe(raw_input);b.update(ds=n,variant=v)
        assert len(block) and block[-1]<len(b['cov'])
        sigma=np.sqrt(b['cov'][block,9,9])/np.maximum(b['log'][block,1],.3)
        reference=np.sqrt(base['cov'][block,9,9])/np.maximum(base['log'][block,1],.3)
        good=np.isfinite(sigma)&np.isfinite(reference)&(reference>0.)
        ratios=sigma[good]/reference[good]
        for tag,y in outputs(b):
            p=publish(b,y);old=nominal[tag]
            start,end=2*block[0],2*block[-1]+2
            # Include the four following packets to allow window revisions to finish.
            after=min(end+8,len(y)-1)
            t0=y[start,0];t1=y[end,0]
            m=(p[:,0]>=t0)&(p[:,0]<=t1)
            p0=publish(base,old)
            dev=p[m,1:4]-p0[m,1:4]
            dev=norm(dev-dev[0])
            length=lambda z,s,e:norm(np.diff(z[s:e+1,1:4],axis=0)).sum()
            dist=length(old,start,end)
            diff=length(y,start,after)-length(old,start,after)
            harm=norm((y[after,1:4]-old[after,1:4]-y[start,1:4]+old[start,1:4])[None])[0]
            err=rms(delta(b,p)[1]);baseape=rms(delta(base,p0)[1])
            row=dict(ds=n,variant=v,case=kind,seconds=duration,rep=idx,model=tag,on=on,
                     first=t0,last=t1,n_packets=len(block),affected=affected,total=total,N=sum(good),
                     amplitude=amp,distance=dist)
            if sign==-1:
                control[tag]=(diff,harm,err,ratios,dev[-1])
            else:
                minus,err0,ape0,u,final=control[tag]
                # Drop the response coefficient on stationary blocks only, never drop APE.
                response=(diff-minus)/(2.*amp*dist) if dist>.5 else np.nan
                both=np.r_[ratios,u]
                row.update(shift1=minus,shift2=diff,sensitivity=response,position=.5*(harm+err0),
                           published=.5*(final+dev[-1]),clean=baseape,ape_neg=ape0,ape_pos=err,
                           mean_delta=(err+ape0)*.5-baseape,
                           noise_ratio=np.median(both) if len(both) else np.nan)
                payload.append(row)
    return payload
def run(count):
    cv2.setNumThreads(1)
    folder=root/'coherent';folder.mkdir(exist_ok=True)
    for k in range(count):
        for v in ['main','wide']:
            for n in routes:
                a=raw(n,v);base=load(n,v)
                nominal=None
                t=a['native'][:,0]
                on=t[0]+8.+((k*7)%count+.5)/count*(t[-1]-t[0]-42.)
                for duration in [1.,4.,12.,30.]:
                    for kind in ['whole','patch','flow']:
                        path=folder/f'{kind}-{duration:g}-{v}-{n}-{k:02d}.csv'
                        if path.exists():continue
                        if time.time()>1797546900:return
                        start=time.perf_counter()
                        if nominal is None:nominal=dict(outputs(base))
                        rows=calculate(a,n,v,on,duration,kind,.03,k,base,nominal)
                        write(path,rows)
                        print(path.name,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':run(24)

"""Cross-check M3ED reference + specific force consistency without estimator poses."""
from kinematic import *
import zipfile,io
def raw_inputs():
    with zipfile.ZipFile(root.parents[4]/'final.zip') as f:
        for n,series in [('m3ed',11),('ponds',13),('sand',12),('city',20)]:
            if n=='m3ed':z=load(n)
            else:
                with np.load(io.BytesIO(f.read(f'c{series}/{n}.npz'))) as b:
                    z={k:b[k] for k in b.files}
            p=np.loadtxt(io.BytesIO(f.read(f'c{series}/{n}-singleMetricFixed/live.txt')))[:,:8]
            yield n,z,p
def check(n,a,span,smooth,delay=0.):
    gt=a['gt'];s=a['stamps']+delay
    gt=gt[(gt[:,0]>=s[0])&(gt[:,0]<s[-1])]
    t=gt[:,0];F,J=integral(dict(a,stamps=s),gt)
    i=np.minimum(t.searchsorted(t-smooth),np.maximum(0,np.arange(len(t))-1))
    j=t.searchsorted(t-span)
    tau=.5*((t-t[j])+(t[i]-t[i[j]]))
    k=np.flatnonzero((tau>=span-.2)&(i[j]>0))
    u=(J-J[i]-gt[:,1:4]+gt[i,1:4])/np.maximum(.001,t-t[i])[:,None]
    g=(u[k]-u[j[k]])/tau[k,None]
    clock=t[k];m=norm(g);g=unit(g)
    first=unit(g[clock<=clock[0]+5.].mean(0));last=unit(g[clock>=clock[-1]-5.].mean(0))
    theta=np.degrees(np.arccos(np.clip(dot(g,first),-1.,1.)))
    delta=np.degrees(np.arccos(np.clip(dot(first,last),-1.,1.)))
    stats=dict(ds=n,span=span,smooth=smooth,delay=delay,length=t[-1]-t[0],N=len(g),
               change=delta,median=np.median(m),p95_angle=np.percentile(theta,95))
    return stats,[dict(ds=n,time=tt,angle=aa,magnitude=mm) for tt,aa,mm in zip(clock,theta,m)]
def main():
    rows=[];trace=[]
    for n,z,p in raw_inputs():
        for span in (2.,5.,10.):
            for delay in (-.02,0.,.02):
                result,series=check(n,z,span,.5,delay)
                rows.append(result)
                if span==5. and delay==0.:
                    print(n,len(z['gt']),round(result['change'],3),round(result['p95_angle'],3))
                    trace+=series
    write('consistency.csv',rows);write('consistency-trace.csv',trace)
if __name__=='__main__':main()

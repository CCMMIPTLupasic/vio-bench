"""Descriptive association of weak-direction triggers with errors on the emitted step."""
import io,json,sys,zipfile
import numpy as np
from audit import CASES,Rotation,d,write_csv,blocks

def run(filename,complete=True):
    paths={};trigger={};refs={}
    for file,name in [(d.parent/'final.zip','shared'),(d.parent/'threshold/runs.zip','gate85'),(filename,None)]:
        with zipfile.ZipFile(file) as z:
            for k in z.namelist():
                if not k.endswith('/result.json'):continue
                meta=json.loads(z.read(k))
                ds,m=meta['record']['ds'],meta['record']['variant']
                if name and m!=name:continue
                p=np.loadtxt(io.BytesIO(z.read(k[:-11]+'live.txt')))
                paths[ds,m]=p
                if m=='geometry':
                    mat=np.array(meta['summary']['shared']['trace'],float)
                    trigger[ds]={}
                    for h,g,w,a in mat:
                        if int(h) not in trigger[ds]:trigger[ds][int(h)]=[a,w,g]
                        else:trigger[ds][int(h)][0]=max(a,trigger[ds][int(h)][0])
                    with zipfile.ZipFile(d.parent/'g1.zip') as pkg:
                        with np.load(io.BytesIO(pkg.read(ds+'.npz'))) as data:
                            refs[ds]=data['gt'],data['lever']
    rows=[];events=[]
    for ds in CASES:
        if ds not in trigger:
            assert not complete
            continue
        p=paths[ds,'geometry'];t=p[:,0]
        g,lever=refs[ds]
        # Last pose at each update. Omit unpaired tail, initialization
        # and endpoints not safely bracketed by the reference.
        k=np.r_[np.flatnonzero(np.diff(p[:,8])),len(t)-1]
        a,b=k[:-1],k[1:]
        i=np.searchsorted(g[:,0],t).clip(1,len(g)-1)
        support=(t>=g[0,0])&(t<=g[-1,0])&(g[i,0]-g[i-1,0]<=.6)
        take=(p[b,8]-p[a,8]==2)&(b-a==2)&support[a]&support[b]
        a,b=a[take],b[take]
        ref=np.stack([np.interp(t,g[:,0],v) for v in g[:,1:4].T],axis=1)
        y=np.linalg.norm(ref[b]-ref[a],axis=1)
        trace=np.array([trigger[ds][int(h)] for h in p[b,8]])
        flagged=trace[:,0]>0
        err={}
        for m in ['geometry','gate85','shared']:
            v=paths[ds,m]
            np.testing.assert_array_equal(v[:,[0,8]],p[:,[0,8]])
            x=v[:,1:4]+Rotation.from_quat(v[:,4:8]).apply(lever)
            err[m]=abs(np.linalg.norm(x[b]-x[a],axis=1)-y)
        for idx,frame in enumerate(b):
            events.append(dict(ds=ds,sec=t[frame]-t[0],head=p[frame,8],flag=int(flagged[idx]),max_alpha=trace[idx,0],truth_m=y[idx],**{m:1000*v[idx] for m,v in err.items()}))
        for flag in [True,False]:
            pick=flagged==flag
            if not np.any(pick):continue
            loss=err['gate85'][pick]
            q=err['shared'][pick]
            geom=err['geometry'][pick]
            rows.append(dict(ds=ds,trigger=int(flag),n=int(sum(pick)),gate_mm=loss.mean()*1000,q_mm=q.mean()*1000,geometry_mm=geom.mean()*1000,
                gate_worse_than_q=float(np.mean(loss>q)),gain_vs_gate_mm=1000*(loss-geom).mean(),median_gain_mm=1000*np.median(loss-geom),**blocks(t[b][pick],loss-geom)))
            print(ds,flag,int(sum(pick)),*np.round([loss.mean()*1000,q.mean()*1000,geom.mean()*1000,np.mean(loss>q),1000*(loss-geom).mean()],3))
    write_csv(d/'events.csv',events)
    write_csv(d/'segments.csv',rows)
if __name__=='__main__':run(d/sys.argv[1],len(sys.argv)==2)

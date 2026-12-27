"""Direct paired trajectory comparisons on the returned GPU estimates. No trajectory rescaling."""
import csv,sys,io,zipfile,os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
root=Path(__file__).parent.resolve()
day=Path(os.environ['DAY'])/'support' if 'DAY' in os.environ else root.parent
sys.path.insert(0,str(day))
from analyze_run import pairs,align
def read(f):
    with open(f) as stream:return list(csv.DictReader(stream))
def save(f,rows):
    with open(f,'w') as stream:
        w=csv.DictWriter(stream,rows[0]);w.writeheader();w.writerows(rows)
def norm(x):return np.linalg.norm(x,axis=1)
routes='m3ed winter summer rosario park garden grass1 grass2 rough sand ponds city'.split()
names=['Tree Tunnel','FoMo winter','FoMo summer','Rosario 03','ROVER Park','ROVER Garden','Grass01','Grass02','Rough Road','Sand','Ponds','UCity']
models=['turn-check','velocity','observer','continuity']
def load(ds,model,z):
    key=ds+'-single'+model+'/live.txt'
    f,=[q for q in z.namelist() if q.endswith('/'+key)]
    p=np.loadtxt(io.BytesIO(z.read(f)))
    g=day/'records'/(ds+'.npz')
    with np.load(g if g.exists() else io.BytesIO(z.read(f'extra/{ds}/{ds}.npz'))) as v:
        j,i=pairs(p[:,0],v['gt'])
        xyz=p[j,1:4]+Rotation.from_quat(p[j,4:8]).apply(v['lever'])
        gt=v['gt'][i,1:4]
    return p[j,0]-p[j[0],0],gt,align(xyz,gt)
def evaluate(ds,model,t,gt,x):
    e=x-gt
    row=dict(ds=ds,model=model,paired=len(t),ape=np.sqrt(np.mean(norm(e)**2)),p95=np.percentile(norm(e),95),end_drift=norm(e[-1:]-e[:1])[0])
    for h in [2,10,30]:
        j=np.searchsorted(t,t+h)
        i=np.flatnonzero(j<len(t))
        i=i[t[j[i]]-t[i]<h+.30];j=j[i]
        diff=e[j]-e[i];disp=gt[j]-gt[i]
        moving=norm(disp)>.5
        u=disp[moving]/norm(disp[moving])[:,None]
        along=(diff[moving]*u).sum(1)[:,None]*u
        val=dict(count=len(i),moving=moving.sum(),vector=norm(diff).mean(),step=np.mean(abs(norm(disp+diff)-norm(disp))),along=np.sqrt(np.mean(norm(along)**2)),across=np.sqrt(np.mean(norm(diff[moving]-along)**2)))
        row.update({name+str(h):v for name,v in val.items()})
    return row
def run(dest,link='continuity-results.zip',partial=False):
    a=zipfile.ZipFile(root/'runs.zip');b=zipfile.ZipFile(root/link)
    rows=read(root/'gpu.csv')+([] if partial else read(root/'link-gpu.csv'))
    by={(r['ds'],r['profile']):r for r in rows if r['mode']=='max'}
    out=[];details=[]
    for n,label in zip(routes,names):
        baseline=by[n,'turn-check']
        report=dict(route=label,ds=n,frames=baseline['frames'],poses=baseline['poses'],matched=baseline['paired'],input_hz=baseline['input_hz'])
        for m in models:
            if partial and m=='continuity' and not any(k.endswith('/'+n+'-singlecontinuity/live.txt') for k in b.namelist()):continue
            t,gt,x=load(n,m,b if m=='continuity' else a)
            if m=='turn-check':ref=t,gt
            else:
                np.testing.assert_array_equal(t,ref[0]);np.testing.assert_array_equal(gt,ref[1])
            val=evaluate(n,m,t,gt,x);details.append(val)
            if (n,m) not in by and partial:continue
            r=by[n,m]
            np.testing.assert_allclose(float(r['ape']),val['ape'],rtol=0,atol=1.e-7)
            report[m+'_ape_m']=r['ape'];report[m+'_fps']=r['fps'];report[m+'_peak_MiB']=r['peak_mib']
            if m!='turn-check':report[m+'_reduction_pct']=100*(1-float(r['ape'])/float(baseline['ape']))
        out.append(report)
    for k in ['ape','vector2','step2','vector10','step10','vector30','step30','along10','across10','end_drift']:
        base={r['ds']:r[k] for r in details if r['model']==models[0]}
        def summary(m):
            g=np.array([100*(1-r[k]/base[r['ds']]) for r in details if r['model']==m])
            return (len(g),int(sum(g>0)),round(float(g.mean()),3),round(float(np.median(g)),3))
        print(k,*[summary(m) for m in models[1:]])
    if partial:return
    assert len(out)==12 and len(details)==48 and len(rows)==54
    save(dest/'summary.csv',out);save(dest/'GPU-all.csv',rows);save(dest/'horizons.csv',details)
if __name__=='__main__':run(Path(sys.argv[1]),*(['seven.zip',True] if '--partial' in sys.argv else []))

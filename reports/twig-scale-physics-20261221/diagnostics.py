"""Offline proxy: which constant scale would match the GT chord of each block?"""
from playback import *
from physics import gates
def evaluate(n):
    a=load(n);c=dict(np.load(ROOT/f'cache/{n}.npz'))
    d=gates(c,a['stamps'],a['acc'])
    p=c['poses'][::2]; t=p[:,0];x=p[:,1:4];arm=Rotation.from_quat(p[:,4:8]).apply(a['lever'])
    g=a['gt'];gt=np.array([np.interp(t,g[:,0],col,left=np.nan,right=np.nan) for col in g[:,1:4].T]).T
    lengths=np.linalg.norm(np.diff(x,axis=0),axis=1)
    start=np.flatnonzero(np.isfinite(c['f'][:,0]))[0]
    rows=[]
    for i in np.flatnonzero(np.isfinite(d['local'])):
        j=start;start=i+1
        dx=x[i+1]-x[j];dr=arm[i+1]-arm[j]
        L=np.linalg.norm(gt[i+1]-gt[j]); D=np.linalg.norm(dx)
        if not np.isfinite(L) or min(D,L)<1. or D<.6*sum(lengths[j:i+1]):continue
        disc=(dx@dr)**2+D**2*(L**2-dr@dr)
        if disc<=0:continue
        scale=(np.sqrt(disc)-dx@dr)/(D*D)
        if scale<=0:continue
        rows.append(dict(route=n,start=t[j]-t[0],end=t[i+1]-t[0],length=L,needed=scale-1,
            stereo=np.average(c['s'][j:i+1],weights=lengths[j:i+1]),score=c['b'][i],raw=c['raw'][i],
            **{k:d[k][i] for k in ('local','sd','white','mu','se','density')}))
    return rows
if __name__=='__main__':
    rows=[];clocks=[]
    for n in cams:
        a=load(n);t=a['pre'][:,0];z=a['stamps']
        clocks.append(dict(route=n,hz=(len(z)-1)/np.ptp(z),pose_hz=(len(t)-1)/np.ptp(t),median_samples=np.median(np.diff(z.searchsorted(t[::2])))))
        rows+=evaluate(n)
    save('frequencies.csv',clocks);save('blocks.csv',rows)
    summary=[]
    for n in list(cams)+['all','M3ED']:
        sub=[r for r in rows if r['route']==n or n=='all' or (n=='M3ED' and r['route'] in list(cams)[:4])]
        if not sub:continue
        get=lambda k:np.array([r[k] for r in sub]); y=get('needed'); mask=np.abs(y)>.02
        med=lambda k:round(100*np.median(get(k)),2)
        print(n,len(sub),mask.sum(),{k:med(k) for k in ('needed','local','score','stereo','white','sd')})
        for k in ('local','raw','score','stereo','mu','zero'):
            x=get(k) if k!='zero' else np.zeros(len(y))
            valid=np.isfinite(x);sel=valid&mask
            r=dict(route=n,model=k,n=int(valid.sum()),median_abs_pp=100*np.median(np.abs(x-y)[valid]),n2=int(sel.sum()),correct=int((x[sel]*y[sel]>0).sum()),silent=int((x[sel]==0).sum()),
            median_abs2_pp=100*np.median(np.abs(x-y)[sel]) if sel.any() else '')
            summary.append(r)
            if n in ('M3ED','all','sand'):print(k,round(r['median_abs_pp'],2),r['correct'],r['silent'],round(r['median_abs2_pp'],2))
    save('summary.csv',summary)

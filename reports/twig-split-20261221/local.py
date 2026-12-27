from analyze import *
def local(n,m):
    ref=dict(np.load('data/'+n+'-eval.npz'))
    p=np.load('paths/'+n+'-'+m+'.npz')['p']
    j,i=pairs(p[:,0],ref['gt'])
    gt=ref['gt'][i,1:4]
    x=p[j,1:4]+Rotation.from_quat(p[j,4:8]).apply(ref['lever'])
    t=p[j,0]-p[j[0],0]
    out=[]
    for b in range(int((t[-1]+.3)//20)):
        keep=(t>=20*b)&(t<20*(b+1))
        if np.sum(keep)<20 or np.ptp(t[keep])<18:continue
        y=gt[keep]
        out.append(dict(route=n,model=m,start=20*b,paired=int(keep.sum()),ape=rms(align(x[keep],y)-y)))
    st=[]
    for dt in (1,5,10):
        k=t.searchsorted(t+dt)
        s=np.flatnonzero(k<len(t));s=s[t[k[s]]-t[s]<dt+.3]
        L=np.linalg.norm(gt[k[s]]-gt[s],axis=1)
        err=np.linalg.norm(x[k[s]]-x[s],axis=1)-L
        err=err[L>.5]
        st.append(dict(route=n,model=m,span=dt,n=len(err),bias=err.mean(),mae=abs(err).mean(),rmse=np.sqrt(np.mean(err**2))))
    return out,st
if __name__=='__main__':
    seg=[];stats=[]
    for n in ROUTES:
        for m in ['strict','split','vision','imu','vis_t']:
            u,v=local(n,m)
            seg.extend(u);stats.extend(v)
        def values(m):return np.array([a['ape'] for a in seg if a['route']==n and a['model']==m])
        print(n,len(values('strict')),sum(values('split')<values('strict')),np.round(100*(values('split')/values('strict')-1),1))
    save('local.csv',seg);save('length.csv',stats)

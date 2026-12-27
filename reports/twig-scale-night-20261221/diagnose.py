from compare import *
def distance(p):
    return np.linalg.norm(np.diff(p,axis=0),axis=1).sum()
def summary(n):
    a=load(n);ref=cams[n][1]
    if n in ('ponds','sand','city') and not (folder/(n+'-pairs.npz')).exists():
        z=sequence(n);f=np.zeros((len(z),4,5));f[:,:,0]=z[:,1:]
        r=f.copy()
        if n!='city':r[:,:,0]=archived(n,variant='Rot')[:,5:]
        signals=dict(t=z[:,0],fixed=f,rot=r)
    else:signals=dict(np.load(folder/(n+'-pairs.npz')))
    tb=sig=signals['t']; mask=signals['rot'][:,:,0]>-90
    ze=trace(**signals,ref=ref,cfg=Policy());j,i=e.pairs(a['live'][:,0],a['gt'])
    gt=a['gt'][i,1:4];p=a['live'][j];est=p[:,1:4]+Rotation.from_quat(p[:,4:8]).apply(a['lever'])
    v=np.load(root.parent/'twig-scale-20261220/follow'/(n+'-agree.npz'))['trace']
    vs=np.linalg.norm(np.diff(a['post'][::2,1:4],axis=0),axis=1)/np.diff(a['post'][::2,0])
    t=p[:,0]
    print(n,'dist',round(distance(gt)),round(distance(est)), 'med speed',np.median(vs).round(2))
    print('start   dist  wanted%   inert%     geo%  medianD   usable%')
    for ts in np.arange(t[0],t[-1]-5,15):
        m=(t>=ts)&(t<ts+15);k=(tb>=ts)&(tb<ts+15);q=(v[:,1]>=ts)&(v[:,1]<ts+15)
        if distance(gt[m])<2:continue
        d=signals['rot'][k][:,:,2][mask[k]]
        print('%4d %7.1f %8.2f %8.2f %8.2f %8.1f %8.1f'%(ts-t[0],distance(gt[m]),100*(distance(gt[m])/distance(est[m])-1),v[q,4].mean()*100,ze[k,2].mean()*100,np.median(d) if len(d) else 0,mask[k].mean()*100))
if __name__=='__main__':
    for n in routes:summary(n)

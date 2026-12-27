from temporal import *
from ref import truth
def compute(n):
    a,m,*_=setup(n)
    (ok,u,J,gap),models,raw,base,valid=signals(a)
    ids=a['id'];k=a['age'];d=a['rho']*float(a['fxB'])
    y,r=truth(n,a,'slerp')
    lidar=r*float(a['fxB'])
    good=m&ok&(r>.025)&(r<1)
    point=[];pred=[]
    for age in [1,3,6,9,0]:
        keep=good if age==0 else good&(k==age)
        ii=np.flatnonzero(keep)
        ii=ii[np.argsort(-k[ii])]
        _,indices=np.unique(ids[ii],return_index=True)
        ii=ii[indices]
        for mode in ('stereo','last','white','split'):
            est=d[ii].copy()
            if mode!='stereo':est+=models[mode][0][ii,3]
            err=abs(est-lidar[ii])
            z=abs(lidar[ii]/np.maximum(est,.01)-1)
            point.append(dict(route=n,age=age,method=mode,N=len(ii),mae=err.mean(),median=np.median(err),Zmed=np.median(z),Z20=(z>.2).mean(),wins=(err<abs(d[ii]-lidar[ii])).mean()))
    for ref in ('slerp','bridge'):
        y,_=truth(n,a,ref);axis=truth(n,a,ref,axis=True)
        keep=m&valid&np.isfinite(y)&(models['split'][0][:,5]>=2)
        for key,z in [('base',0*raw),('raw',raw),('drift',models['drift'][1]),('split',models['split'][1])]:
            err=abs(y-dot(axis,base+z))[keep]
            pred.append(dict(route=n,reference=ref,method=key,N=keep.sum(),ids=len(np.unique(ids[keep])),median=np.median(err),mae=err.mean(),bad=(err>2).mean(),cost=np.mean(np.log1p(err**2))))
    return point,pred
if __name__=='__main__':
    data=[compute(n) for n in names]
    save('depth',sum([x[0]for x in data],[]));save('pred',sum([x[1]for x in data],[]))

from grove import *
import cv2
def crop(img,c):
    return cv2.getRectSubPix(img,(17,17),tuple(c.astype(float)),patchType=cv2.CV_32F).astype(float)
def evidence(n):
    z=np.load('inputs/'+n+'.npz')
    F,x,gt,flow=[z[k] for k in ('F','xy','gt','flow')]
    a,b=[cv2.imread('inputs/'+n+str(i)+'.png',0)for i in [0,1]]
    mix,d=patch(x,flow)
    out=[]
    for i in np.flatnonzero((F[:,7]==1)&(norm(F[:,5:7]-gt)>1)):
        u,v=x[i]
        pred=F[i,5:7]
        same=norm(flow[v-8:v+9,u-8:u+9]-flow[v,u])<=1
        src=crop(a,x[i])
        better=(src-crop(b,gt[i]))**2-(src-crop(b,pred))**2
        out.append(dict(route=n,idx=i,x=u,y=v,epe=norm(pred-gt[i]),fb=F[i,8],mix=mix[i],aligned=d[i]@(pred-gt[i])>0,
                     agree=same.sum(),all_delta=better.sum(),same_delta=better[same].sum(),other_delta=better[~same].sum(),
                     center_delta=better[6:11,6:11].sum(),flip=(better.sum()>0 and better[same].sum()<0)))
    return out
if __name__=='__main__':
    rows=[]
    for n in ('Grove2','Grove3'):
        r=evidence(n)
        print(n,len(r),{k:sum(t[k]>0 for t in r)for k in ('aligned','all_delta','same_delta','other_delta','center_delta','flip')})
        rows.extend(r)
    save('explain',rows)

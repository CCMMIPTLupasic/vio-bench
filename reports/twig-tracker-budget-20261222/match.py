"""Diagnostic tests on identical tracks with two-dimensional ground truth."""
import cv2,numpy as np,csv
cv2.setNumThreads(1)
def norm(x):return np.linalg.norm(x,axis=-1)
def lk(a,b,u,guess,w,level):
    u=np.array(u,'float32').reshape(-1,1,2).copy()
    v,s,_=cv2.calcOpticalFlowPyrLK(a,b,u,np.array(guess,'float32').reshape(-1,1,2).copy(),winSize=(w,w),maxLevel=level,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,criteria=(3,30,.01))
    return v[:,0],s[:,0]>0

def compare(n):
    z=np.load('inputs/'+n+'.npz');mask=z['F'][:,7]==1
    a,b=[cv2.imread('inputs/'+n+str(i)+'.png',0)for i in [0,1]]
    u,F,gt=z['xy'][mask],z['F'][mask],z['gt'][mask]
    old=F[:,5:7]
    check,s=lk(a,b,u,u,17,3)
    np.testing.assert_allclose(check,old,atol=.01,rtol=0.)
    e=norm(old-gt)
    out=[];cases={'e':e,'gt':gt,'u':u,'old':old}
    def add(test,r,ok):
        cases[test]=r
        for threshold in (1,2,3):
            bad=e>threshold
            now=(r>threshold)|~ok
            out.append(dict(route=n,model=test,threshold=threshold,N=len(u),bad=bad.sum(),rescued=(bad&~now).sum(),spoiled=(~bad&now).sum(),failed=(~ok).sum(),remaining=now.sum(),mae=r[ok].mean(),p95=np.percentile(r[ok],95)))
    add('base',e,np.ones(len(e),bool))
    candidates=F[:,:15].reshape(-1,3,5)
    err=norm(candidates[:,:,:2]-gt[:,None])
    result=np.where(candidates[:,:,2]>0,err,np.inf).min(1)
    add('oracle_window',result,np.ones(len(e),bool))
    for w in [5,9,17,25]:
        for label,guess,level in [('perfect',gt,0),('refine',old,0),('perfect_pyramid',gt,3)]:
            v,ok=lk(a,b,u,guess,w,level)
            add(label+str(w),norm(v-gt),ok)
    np.savez_compressed('ct/'+n+'-matches',**cases)
    return out
if __name__=='__main__':
    rows=compare('Grove2')+compare('Grove3')
    with open('matches.csv','w')as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    for m in sorted(set(r['model']for r in rows)):
        a=[r for r in rows if r['model']==m and r['threshold']==1]
        print(m,*(sum(r[k]for r in a)for k in ('bad','rescued','spoiled','failed','remaining')))

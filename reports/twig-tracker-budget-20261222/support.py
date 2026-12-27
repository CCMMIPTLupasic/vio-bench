"""Hold the search and evaluator fixed. Only which source pixels enter the score changes."""
from match import norm,cv2,csv,np
def sample(im,x):
    return cv2.getRectSubPix(im,(17,17),tuple(x.astype(float)),patchType=cv2.CV_32F)
def solve(a,b,u,p,masks,r=12):
    template=sample(a,u)
    center=np.rint(p).astype(int)
    target=cv2.getRectSubPix(b,(2*r+17,2*r+17),tuple(center.astype(float)),patchType=cv2.CV_32F)
    # Include the exact KLT candidate. Refine winning translations to the nearest 1/4 px.
    grid=np.stack(np.meshgrid(np.arange(-1,2),np.arange(-1,2)),axis=-1).reshape(-1,2)
    anchors=[]
    for mask in masks:
        s=cv2.matchTemplate(target,template,cv2.TM_SQDIFF,mask=mask.astype(np.uint8))
        j,i=np.unravel_index(s.argmin(),s.shape)
        anchors.append(center+[i-r,j-r])
    best=[]
    for mask,anchor in zip(masks,anchors):
        candidates=np.vstack([p,anchor]).astype(float)
        for step in (0.,.5,.25):
            if step:
                candidates=winner+step*grid
            losses=[np.sum((sample(b,v)[mask]-template[mask])**2) for v in candidates]
            winner=candidates[np.argmin(losses)]
        best.append(winner)
    return np.array(best)
def analyze(n):
    z=np.load('inputs/'+n+'.npz');mask=z['F'][:,7]==1
    a,b=[cv2.imread('inputs/'+n+str(i)+'.png',0)for i in [0,1]]
    u,F,gt=z['xy'][mask],z['F'][mask],z['gt'][mask];flow=z['flow']
    old=F[:,5:7];err=norm(old-gt);res=[]
    rng=np.random.default_rng(42)
    for (x,y),p in zip(u,old):
        delta=norm(flow[y-8:y+9,x-8:x+9]-flow[y,x])
        same=delta<=1
        blank=np.ones_like(same)
        shuf=same.ravel().copy()
        ix=np.delete(np.arange(289),144)
        shuf[ix]=rng.permutation(shuf[ix])
        masks=np.array([blank,same,shuf.reshape(17,17),delta<=.5,delta<=2])
        res.append(solve(a,b,np.array([x,y]),p,masks))
    pred=np.array(res)
    np.savez_compressed('ct/'+n+'-support',pred=pred,gt=gt,old=old)
    out=[]
    for j,key in enumerate(('all','oracle1','random','oracle05','oracle2')):
        e=norm(pred[:,j]-gt)
        for t in (1,2,3):
            bad=err>t;new=e>t
            out.append(dict(route=n,model=key,threshold=t,N=len(e),base=bad.sum(),rescued=(bad&~new).sum(),spoiled=(~bad&new).sum(),remaining=new.sum(),mae=e.mean(),p95=np.percentile(e,95)))
    return out
if __name__=='__main__':
    rows=analyze('Grove2')+analyze('Grove3')
    with open('support.csv','w')as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    for r in rows:
        if r['threshold']==1:print(r)

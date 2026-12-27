"""Diagnostic only. Does backward disagreement also say which way to correct a match?"""
from conditional import *
def vector(z):
    ok=z[:,11:15].reshape(-1,2,2).astype(bool).all(2)
    d=z[:,2:10].reshape(-1,2,2,2).mean(2)
    return np.where(ok[:,:,None],d,0).sum(1)/np.maximum(1,ok.sum(1))[:,None],ok.sum(1)

def stats(n,branch,vec,y,valid):
    result=[]
    length=np.linalg.norm(vec,axis=1)
    for tag,use in [('pairs',valid==2),('pair',valid==1),('any',valid>0)]:
        for subset,b in [('all',use),('gt1',use&(length>1.))]:
            if b.sum()==0:continue
            u,v=vec[b],y[b]
            before=np.linalg.norm(v,axis=1)
            after=np.linalg.norm(v-u,axis=1)
            result.append(dict(route=n,group=branch,availability=tag,subset=subset,N=b.sum(),
                       same=np.mean((u*v).sum(1)>0),improves=np.mean(after<before),mae=before.mean(),
                       corrected=after.mean(),median=np.median(before),median_corrected=np.median(after)))
    return result
def run():
    out=[]
    for n in forests:
        z=read_route(n)
        d,k=vector(np.load('measurements/'+n+'-stencil.npz')['data'][z['ids']])
        from geometry import geometry
        _,y,v,normal=geometry(n)
        proj=(d*normal).sum(1)
        for group,mask in dict(all=np.ones(len(d),bool),**z['mask']).items():
            out+=stats(n,group,proj[mask,None],v[mask,9:10],k[mask])
    z=np.genfromtxt('inputs/grove.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
    for scene in ('Grove2','Grove3'):
        v=z[(z['scene']==scene)&(z['accepted']==1)]
        images=[cv2.imread('inputs/'+scene+str(i)+'.png',0)for i in [0,1]]
        rows=np.column_stack([v[k]for k in ('x','y','x','y','vx','vy')])
        d,k=vector(sample(*images,rows))
        out+=stats(scene,'EPE',d,np.column_stack([v['dx'],v['dy']]),k)
    save('signed',out)
if __name__=='__main__':run()

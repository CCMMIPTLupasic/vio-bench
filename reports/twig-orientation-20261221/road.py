"""Road normals from the near lower field of the stereo camera. No poses or GT used."""
from build import *
def plane(g,fb):
    p=g[:,:,:3];z=p[:,:,2]
    use=(z>2)&(z<14)&(p[:,:,1]>.5)&(abs(p[:,:,0])<3.)&(abs(g[:,:,4])>.65)
    a=p[use].astype(float)
    if len(a)<80:return np.full(3,np.nan),0,np.nan
    ray=a/a[:,2:];d=fb/a[:,2]
    # Corrected disparity is affine in a ray for a planar patch.
    w=np.ones(len(d))
    for k in range(7):
        c=np.linalg.lstsq(ray*w[:,None],d*w,rcond=None)[0]
        e=d-np.einsum('ij,j->i',ray,c)
        w=1/np.hypot(1,e/.5)
    n=-c/np.linalg.norm(c);q=abs(e)<.75
    if n[1]>-.75 or q.sum()<60 or q.mean()<.5:n[:]=np.nan
    return n,q.sum(),np.median(abs(e))
def run(name):
    d=load(name);g=np.load('../twig-localmap-20261221/maps/'+name+'.npz')['grids']
    rows=[]
    for i,x in enumerate(g):
        normal,k,err=plane(x,d['fb'])
        rows.append(dict(route=name,idx=i,nx=normal[0],ny=normal[1],nz=normal[2],support=k,residual=err))
    return rows
if __name__=='__main__':save('planes.csv',sum(map(run,ROUTES),[]))

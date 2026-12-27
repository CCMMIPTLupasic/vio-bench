from location import *
from geometry import geometry
from stencil import image
n='m3ed'
a=read_route(n)
J,y,v,norm=geometry(n)
z=np.load('measurements/m3ed-stencil.npz')['data'][a['ids']]
d,k=vector(z)
delta=correction(d,np.load('fits/location.npz')[n])
new=y-(delta*norm).sum(1)
ix=np.flatnonzero(a['mask']['twig']&(k==2)&(abs(y)>1)&(abs(new)<.8)&(v[:,3]>60)&(v[:,3]<580)&(v[:,4]>60)&(v[:,4]<340))
def contrast(i):
    frame,x,y=v[i,[0,3,4]].astype(int)
    return image(n,frame+1)[y-24:y+24,x-37:x+37].std()
i=max(ix,key=contrast)
print(len(ix),i,y[i],new[i],v[i],d[i],delta[i])
frame=int(v[i,0])
np.savez_compressed('example',before=image(n,frame),after=image(n,frame+1),data=v[i],normal=norm[i],back=z[i,:10].reshape(5,2),error=y[i],corrected=new[i])

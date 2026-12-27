from replay import *
from evaluate import pair
import io,zipfile,csv
def data(ds):
 a=open_case(next((HERE/'runs/anchor10').glob('??'+ds)))
 with zipfile.ZipFile('../gyrogroup/base.zip') as z:
  a['ref']=np.loadtxt(io.BytesIO(z.read('r3/'+ds+'-full/live.txt')))[:,:8]
 return a

def solve(a,cal):
 out,h=packets(a,cal,preferred_tracks=32)
 p=emit(a,tilt(a,out,3))
 return out,p,h

def position(a,out):
 q=out[:,1:4]+Rotation.from_quat(out[:,4:8]).apply(a['lever'])
 u,v=pair(out[:,0],a['gt'])
 y=a['gt'][v,1:4];x=q[u]
 b=x.mean(0);c=y.mean(0)
 U,_,V=np.linalg.svd((x-b).T@(y-c))
 U[:,-1]*=np.sign(np.linalg.det(U@V))
 return out[u,0]-out[0,0],(x-b)@(U@V)+c,y
def diag(ds):
 a=data(ds);cal=course(a,warmup=25)
 raw,p,h=solve(a,cal)
 t,x,y=position(a,p)
 e=x-y
 gain=np.sum((y-y.mean(0))*(x-x.mean(0)))/np.sum((x-x.mean(0))**2)
 err=np.linalg.norm(e,axis=1)
 q=np.linalg.norm(e[-1]-e[0])
 print(ds,'baseline',round(metric(a,p),5),'ref',round(metric(a,a['ref']),5),'diff',round(np.max(np.linalg.norm(p[:,1:4]-a['ref'][:,1:4],axis=1)),5),'native',round(metric(a,a['head']),3),'gain',round(gain,4),'debiased',round(np.mean(np.sum((e+(gain-1)*(x-x.mean(0)))**2,axis=1))**.5,4),'max',np.round([t[err.argmax()],err.max(),q],3),flush=True)
 np.savez_compressed(ds+'.npz',p=p,raw=raw,ref=a['ref'],profile=np.asarray(h,float),t=t,x=x,y=y,gyro=cal[1].as_quat(),course=cal[0],covered=cal[2])
if __name__=='__main__':
 for ds in DS:diag(ds)

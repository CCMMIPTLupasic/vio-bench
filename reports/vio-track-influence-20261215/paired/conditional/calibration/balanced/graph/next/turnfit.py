from turns import *
from model import regression
def series(a,span=1.,prior=.03):
    t,d,v,z,h,w=axes(a)
    k=0
    samples=[]
    for j in range(len(t)):
        if t[j]+d[j]-t[k]<span:continue
        sl=slice(k,j+1);dt=d[sl].sum()
        if (d[sl]@v[sl])/dt>.15:
            r=h[sl].sum()/dt; y=(z[sl]-h[sl]).sum()/dt
            samples.append([r,y])
        k=j+1
        if len(samples)>=8:
            yield j+1,*regression(samples,prior=prior)
if __name__=='__main__':
 for n in routes:
    a=case(n)
    print(n)
    arr=np.array(list(series(a)))
    for f in [20,45,75,120,150,185,300,390]:
        m=arr[a['native'][arr[:,0].astype(int),0]-a['native'][0,0]<f]
        if len(m):print(f,*np.round(m[-1,1:]*[1000,100,100],3))
        if f>a['native'][-1,0]-a['native'][0,0]:break

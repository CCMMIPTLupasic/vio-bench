from filters import *
def signal(d,z):
    t=d['t'];h=d['h']
    x=kalman(z,h,True)/(-h)
    y,w,dt,_=z.T
    r=(y+h*np.r_[0,x[:-1]])
    return np.c_[t-t[0],x,y,w,r,r*np.sqrt(w)]
def altered(d,sign=-1,frac=.5,mag=.1):
    j=int(len(d['t'])*frac)
    v=d['v'].copy();v[:j]*=1+sign*mag;v[j:]*=1-sign*mag
    return motion(d['t'],v,d['f'])
if __name__=='__main__':
 for n in ('sand','ponds','m3ed'):
    d=dict(np.load(cache/f'{n}.npz'))
    s1=signal(d,d['z']);s2=signal(d,altered(d)); t=s1[:,0]
    print(n)
    for i in np.arange(0,t[-1],6.):
        if i<t[-1]/2-12:continue
        row=[i]
        for s in [s1,s2]:
            t,x,y,w,r,u=s[(t>=i)&(t<i+6)].T if False else s[(s[:,0]>=i)&(s[:,0]<i+6)].T
            row+= [round(x[-1],2),round(w.sum(),1),round(np.average(y,weights=w),2),round(r@w/w.sum()**.5,2)]
        print(*row)
    print()

from axes import *
def fits(a,span=.35):
 ids,u,b=zip(*vector_pairs(a,span));u,b=np.array(u),np.array(b)
 for end,count in a['edges'][24::10]:
    idx=np.searchsorted(ids,end,side='right')
    if idx<10:continue
    f=np.array([regression(np.c_[x,y]) for x,y in zip(u[:idx].T,b[:idx].T)])
    kx,sx=f[0,1:];ky,sy=f[1,1:]
    yield end,kx,sx,ky,sy,abs(kx-ky)/np.hypot(sx,sy),abs(ky)/sy
if __name__=='__main__':
 for n in routes:
    a=case(n); f=np.array(list(fits(a)))
    print(n)
    for row in f[::max(1,len(f)//6)]:print(round(a['native'][int(row[0]),0]-a['native'][0,0]),np.round(row[1:]*[100,100,100,100,1,1],2))
    print('trigger',len(f[(f[:,5]>3)&(f[:,6]>3)]),len(f))

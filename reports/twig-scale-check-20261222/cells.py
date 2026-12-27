from trials import *
def mass(pts,size):
    z=(pts[:,2:4]//size).astype(int);m=np.bincount(z[:,0]*100+z[:,1])
    return len(pts)**2/(m@m),m.max()/len(pts)
if __name__=='__main__':
    for n in ns:
        a=obs(n);cut=np.r_[0,a['cut']];d=[]
        for frac in [0,.5]:
            h=np.load(filename(n,'old',frac,0)+'.npz')['h'];ix=np.flatnonzero(h[:,13])[:45]+int(len(a['t'])//2*frac)
            z=[a['rows'][cut[i]:cut[i+1]] for i in ix]
            if z:
                d.extend([np.median([mass(v,s)[0]for v in z])for s in [34,68,136]])
                d.extend([np.median([mass(v,68)[1]for v in z]),np.median([np.min(np.bincount((v[:,2]>320).astype(int)+2*(v[:,3]>200),minlength=4))for v in z])])
        print(n,np.round(d,2))

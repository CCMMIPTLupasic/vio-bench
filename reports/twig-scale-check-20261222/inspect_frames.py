from trials import *
def inspect(n):
    a,init,st,w,acc,corr,meta=load(n) if n in GT else cached(n)
    out=[]
    boundaries=np.r_[0,a['cut']]
    for k in range(len(init)//2):
        section=slice(boundaries[k],boundaries[k+1]);v=meta[section];pts=a['rows'][section];d=pts[:,6]*a['fb']
        if not len(v):continue
        out.append(dict(route=n,packet=k,points=len(v),back=np.median(v[:,0]),photo=np.median(v[:,1]),depth=np.median(d),spread=np.median(v[:,3]),coverage=np.mean(v[:,4]),change=np.median(abs(d-v[:,5])),distance=np.linalg.norm(np.diff(pts[:,[2,3,4,5]].reshape(-1,2,2),axis=1),axis=2).mean(),u=np.std(pts[:,2]),v=np.std(pts[:,3])))
    return out
if __name__=='__main__':
    data=[r for n in ns for r in inspect(n)]
    save('features',data)
    for n in ns:
        for i in ([0,1] if n=='hall_night' else [1]):
            r=[r for r in data if r['route']==n]
            r=r[i*len(r)//2:i*len(r)//2+40]
            print(n,i,np.round([np.median(col(r,k)) for k in list(r[0])[2:]],3))

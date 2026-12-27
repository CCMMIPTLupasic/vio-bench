from engine import *
def one(n):
    w=Replay(n,[421]);w.evaluate('base')
    a=np.load('trace/'+n+'.npz');t=a['t'];q=R.from_rotvec(a['q'])
    dq=(q[:-1].inv()*q[1:]).as_rotvec()
    w.evaluate('far',rotate(w.b,q))
    rows=[]
    for l in np.arange(0,t[-1]-t[0],20.):
        active=(t[1:]>=t[0]+l)&(t[1:]<t[0]+l+20)
        cum=R.identity();rot=[cum]
        for x in R.from_rotvec(np.where(active[:,None],0.,dq)):
            cum=cum*x;rot.append(cum)
        w.evaluate('off'+str(int(l)),rotate(w.b,R.concatenate(rot)))
        rows.append(dict(route=n,start=t[0]+l,end=min(t[-1],t[0]+l+20),steps=int(np.sum(active&(np.linalg.norm(dq,axis=1)>1.e-10))),yaw=np.rad2deg(-dq[active,1].sum()),base=w.results[0]['ape'],far=w.results[1]['ape'],drop=w.results[-1]['ape'],change=w.results[-1]['ape']-w.results[1]['ape']))
    save('trace/'+n+'-blocks.csv',rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2)as pool:save('blocks.csv',sum(pool.map(one,['sand','ponds','city','m3ed']),[]))

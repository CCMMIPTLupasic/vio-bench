from trace_turn import *
from analyze_transfer import yaw
def one(n):
    v,ref=dataset(n)
    t=ref['pre'][:,0];G,p,u,ok=reference(n,t)
    a=np.load('result/'+n+'-epi.npz')
    M=dict(np.load('gaps/'+n+'-obs.npz'))
    M.update(base=v['base'],weight=v['softpoint'],gyro=a['gyro'])
    for k in ['native','pre']:
        q=R.from_quat(ref[k][:,4:])
        M[k]=(q[:-1].inv()*q[1:]).as_rotvec()
    out=[]
    valid=ok[1:]&ok[:-1]&np.isfinite(M['gyro'][:,0])
    for key,inc in M.items():
        good=np.isfinite(inc[:,0])
        x=np.where(good[:,None],inc,M['gyro'])
        rr=R.from_rotvec(np.nan_to_num(x))
        chain=[R.identity()]
        for q in rr:chain.append(chain[-1]*q)
        est=R.concatenate(chain)
        for span in (1,10,42,167):
            ii=np.flatnonzero(np.convolve(valid.astype(int),np.ones(span),'valid')==span)
            jj=ii+span
            e=yaw(G[ii]*est[ii].inv()*est[jj]*G[jj].inv(),u)
            y=np.rad2deg(e)/(span*.12 if span==1 else 1.)
            out.append(dict(route=n,model=key,span=span,used=(good&valid).sum(),n=len(ii),rmse=np.mean(y*y)**.5,mae=abs(y).mean(),mean=y.mean()))
    return out
if __name__=='__main__':
    data=sum(map(one,ROUTES[:4]),[])
    save('continuous.csv',data)
    for m in ['base','weight','fill','fill_w','gyro','native','pre']:
        z=[]
        for s in (1,10,42,167):
            r=[x for x in data if x['span']==s and x['model']==m]
            z.append(np.average([v['rmse']**2 for v in r],weights=[v['n']for v in r])**.5)
            if s==1:used=sum(v['used']for v in r)
        print(m,used,np.round(z,4))

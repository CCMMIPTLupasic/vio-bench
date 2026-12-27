from kinematic import *
from scipy.stats import spearmanr
from scipy.spatial.transform import Slerp
def report(a,boot):
    n=a['ds'];v=a['variant']
    good=np.isfinite(a['cov'][:,9,9])
    C=a['cov'][good];B=boot['cov'][good]
    q=R.from_quat(a['pre'][2::2,4:][good])
    D=np.einsum('nij,jk->nik',q.as_matrix(),a['T'][:3,:3])
    def variances(M):
        rot=np.einsum('nki,nkl,nli->ni',D,M[:,3:6,3:6],D)
        return np.sqrt(np.maximum(0.,np.c_[rot,M[:,9,9]]))
    H=variances(C);E=variances(B)
    targets={'grid':E}
    if n=='m3ed':
        y=a['pre'];gt=a['gt']
        t=y[::2,0]
        qa=R.from_quat(y[::2,4:])
        qgt=Slerp(gt[:,0],R.from_quat(gt[:,4:]))(t)
        d=((qa[:-1]*qgt[:-1].inv()*qgt[1:])*qa[1:].inv()).as_rotvec()[good]
        x=np.stack([np.interp(t,gt[:,0],c) for c in gt[:,1:4].T],axis=1)
        l=norm(np.diff(x,axis=0))[good]
        step=norm(np.diff(y[::2,1:4],axis=0))[good]
        err=abs(step-l)/np.maximum(.3,step)*a['log'][good,1]
        targets['gt']=np.abs(np.c_[vecmul(D.transpose(0,2,1),d),err])
    output=[]
    for label,truth in targets.items():
        for key,predict in [('posterior',H),('count',np.tile(1./np.sqrt(a['log'][good,2:3]),(1,4))),('grid',E)]:
            if key=='grid' and label=='grid':continue
            for i,name in enumerate(['pitch','yaw','roll','scale']):
                h=predict[:,i];e=truth[:,i]
                idx=np.argsort(h);k=len(h)//4
                lo,hi=np.median(e[idx[:k]]),np.median(e[idx[-k:]])
                output.append(dict(ds=n,variant=v,target=label,proxy=key,axis=name,N=len(h),
                            rho=spearmanr(h,e).statistic,low=lo,high=hi,ratio=hi/max(lo,1.e-12),
                            median=np.median(e),predicted=np.median(h)))
    return output
if __name__=='__main__':
    rows=[]
    for v in ['main','wide']:
        for n in routes:
            f=root/f'{n}-{v}-boot128.npz'
            if not f.exists():continue
            with np.load(f) as b:rows.extend(report(load(n,v),b))
    write('uncertainty.csv',rows)
    for r in rows:
        if r['proxy']=='posterior' and r['axis']=='scale' or r['target']=='gt':
            print(r['ds'],r['variant'],r['proxy'],r['target'],r['axis'],r['N'],'rho %.2f ratio %.2f'%(r['rho'],r['ratio']))

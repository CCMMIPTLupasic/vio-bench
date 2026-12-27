from third import complete
from diagnostics import analyze,reference,net,truth
from summary import *
from scipy.spatial.transform import Rotation as R
def propagate(v,gt,up):
    mats=R.from_rotvec(v).as_matrix()
    z=np.eye(3);chain=[z]
    for m in mats:
        z=np.dot(z,m);chain.append(z)
    return R.from_matrix(np.asarray(chain))
def one(n):
    v=complete(n);o,gt=truth(n)
    t=o['t'];G,_,up,valid=reference(n,t)
    raw=np.load('result/'+n+'-epi.npz')['gyro']
    good=valid[1:]&valid[:-1]&np.isfinite(raw[:,0])
    rows=[]
    for m in ['base','gyro','isotropic','softpoint','soft_shuffle','parallel','cross']:
        obs=np.where(np.isfinite(v[m]),v[m],raw)
        rot=propagate(np.nan_to_num(obs),G,up)
        for width in [10,42,167]:
            for typ in ['complete','filled']:
                mask=good&v['ok_base'] if typ=='complete' else good
                j=np.where(np.convolve(mask.astype(int),np.ones(width,dtype=int),'valid')==width)[0]
                if not len(j):continue
                q=G[j]*rot[j].inv()*rot[j+width]*G[j+width].inv()
                x=q.as_quat()
                error=(np.rad2deg(2*np.arctan2(np.einsum('ij,j->i',x[:,:3],up),x[:,3]))+180)%360-180
                rows.append(dict(route=n,model=m,span=width,seconds=width*.12,mode=typ,n=len(j),rmse=np.mean(error**2)**.5,mae=abs(error).mean(),mean=error.mean(),p95=np.percentile(abs(error),95)))
    return rows
if __name__=='__main__':
    a,e,f,s=analyze(complete)
    for k,v in [('all_angles',a),('all_cases',e),('all_det',f),('all_steps',s)]:save(k+'.csv',v)
    save('horizons.csv',sum(map(one,ROUTES[:4]),[]))
    for k in [10,42,167]:
        rows=[r for r in read('horizons')if int(r['span'])==k and r['mode']=='filled']
        print('steps',k)
        for m in ['base','softpoint','gyro']:
            print(m,np.round([float(r['rmse'])for r in rows if r['model']==m],4))
    for m in ['base','gyro','softpoint','soft_shuffle','cross','normalized','parallel']:
        g=[r for r in a if r['model']==m]
        print(m,np.round([r['rmse']for r in g],4),np.round(np.average([r['rmse']**2 for r in g],weights=[r['n']for r in g])**.5,4))

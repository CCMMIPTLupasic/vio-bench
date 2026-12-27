from measure import *
from klt_heading import sequence
def overlay(w,z,source,mode):
    logs=sequence(z,source,mode)
    q=chain(z['u']*logs[:,:1])
    return rotate(w.b,q),logs
def one(n):
    w=Replay(n,[421]);w.evaluate('original')
    z=dict(np.load('signals/'+n+'.npz'));stats=[]
    for src in ['base']:
        for m in ['residual','joint','joint_control','joint_residual']:
            b,a=overlay(w,z,src,m);w.evaluate(src+'_'+m,b)
            r=w.results[-1]
            stats.append(dict(route=n,model=r['model'],ape=r['ape'],pct=100*(r['ape']/w.expected[421]-1),active=(a[:,1]>0).sum(),mean=a[:,1].mean(),net=np.rad2deg(a[:,0].sum()),max_rot=np.rad2deg(abs(np.cumsum(a[:,0])).max())))
        save('trials/joint-'+n+'.csv',stats)
    return stats
if __name__=='__main__':
    Path('trials').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3)as pool:save('joint.csv',sum(pool.map(one,['sand','ponds','m3ed','city','summer','winter','rosario']),[]))

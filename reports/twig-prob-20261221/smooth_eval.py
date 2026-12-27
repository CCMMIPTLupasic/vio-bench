from replay_transfer import *
from smooth_turn import RobustTurn as Alternative
def job(n):
    v,ref=dataset(n)
    out={}
    for tag in ('base','softpoint'):
        for mode in ('pair','ewma'):
            u,tr=poses(ref,v[tag],Alternative(rate_correction=value(),mode=mode))
            out[tag+'_'+mode+'_us']=u
    np.savez_compressed('smooth/'+n+'.npz',**out)
    return run_one(n,source='smooth',dest='paths_smooth')
if __name__=='__main__':
    for d in ['smooth','paths_smooth']:Path(d).mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2)as pool:save('smooth.csv',sum(pool.map(job,['sand','ponds','m3ed','city','summer','winter','rosario']),[]))
